"""Opt-in vLLM plugin: exact-shape SM89 dispatch with ordinary linear fallback.

No installed vLLM source files are edited. General-plugin discovery occurs in
both API and worker processes; model construction installs methods only on
unquantized BF16 projections whose shapes have passed held-out validation.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

_REGISTERED = False


def register():
    global _REGISTERED
    if _REGISTERED or os.environ.get("L40_ENABLE_SKINNY") != "1":
        return
    _REGISTERED = True
    import torch
    from l40_projection.skinny import linear
    from torch import nn
    from vllm import envs
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )
    from vllm.models.qwen4_exp.nvidia import low_latency_gemm as upstream
    from vllm.platforms import current_platform
    from vllm.utils.torch_utils import direct_register_custom_op

    path = Path(os.getenv("L40_SKINNY_PLANS", Path(__file__).with_name("plans.json")))
    raw = path.read_bytes()
    plans = {(p["M"], p["N"], p["K"]): (p["bn"], p["warps"]) for p in json.loads(raw)}
    shapes = {(n, k) for _, n, k in plans}

    def operator(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if (
            not envs.VLLM_BATCH_INVARIANT
            and x.ndim == weight.ndim == 2
            and x.dtype == weight.dtype == torch.bfloat16
            and x.is_cuda
            and weight.is_cuda
            and x.device == weight.device
            and x.stride(1) == 1
            and weight.is_contiguous()
            and x.shape[1] == weight.shape[1]
        ):
            plan = plans.get((x.shape[0], weight.shape[0], weight.shape[1]))
            if plan is not None:
                return linear(x, weight, *plan)
        return torch.nn.functional.linear(x, weight)

    def fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return x.new_empty((*x.shape[:-1], weight.shape[0]))

    direct_register_custom_op(op_name="l40_skinny_linear", op_func=operator, fake_impl=fake)

    class Apply:
        def apply(self, layer: nn.Module, x, bias=None):
            if bias is None and not envs.VLLM_BATCH_INVARIANT:
                return torch.ops.vllm.l40_skinny_linear(x, layer.weight)
            return super().apply(layer, x, bias)

    class L40LinearMethod(Apply, UnquantizedLinearMethod):
        pass

    class L40EmbeddingMethod(Apply, UnquantizedEmbeddingMethod):
        pass

    original = upstream.enable_qwen4_exp_low_latency_gemm

    def enable(module, dtype):
        if current_platform.get_device_capability() != (8, 9) or dtype != torch.bfloat16:
            return original(module, dtype)
        installed = []
        for name, child in module.named_modules():
            is_linear = (
                isinstance(child, LinearBase)
                and type(child.quant_method) is UnquantizedLinearMethod
            )
            is_head = isinstance(child, ParallelLMHead) and type(child.quant_method) in (
                UnquantizedEmbeddingMethod,
                UnquantizedLinearMethod,
            )
            if not (is_linear or is_head):
                continue
            weight = getattr(child, "weight", None)
            if weight is None or weight.ndim != 2 or tuple(weight.shape) not in shapes:
                continue
            child.quant_method = L40LinearMethod() if is_linear else L40EmbeddingMethod()
            installed.append({"name": name, "shape": list(weight.shape)})
        print(
            "[L40_SKINNY] "
            + json.dumps(
                {
                    "pid": os.getpid(),
                    "layers": len(installed),
                    "plan_sha256": hashlib.sha256(raw).hexdigest(),
                }
            ),
            flush=True,
        )
        if os.environ.get("L40_PLUGIN_EVIDENCE"):
            target = Path(os.environ["L40_PLUGIN_EVIDENCE"])
            target.mkdir(parents=True, exist_ok=True)
            with (target / f"installed_{os.getpid()}.jsonl").open("a") as f:
                f.write(
                    json.dumps(
                        {
                            "model_class": type(module).__name__,
                            "layers": installed,
                            "plans_sha256": hashlib.sha256(raw).hexdigest(),
                        }
                    )
                    + "\n"
                )

    upstream.enable_qwen4_exp_low_latency_gemm = enable
    for name in ["vllm.models.qwen4_exp.nvidia.model", "vllm.models.qwen4_exp.nvidia.mtp"]:
        if name in sys.modules:
            sys.modules[name].enable_qwen4_exp_low_latency_gemm = enable
