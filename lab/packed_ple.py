"""Single-device, inference-only GGUF PLE lookup. No change to installed vLLM.
Expected GGUF tensors have row width 128 and llama.cpp Q8_0 or IQ4_NL records.
The vLLM integration below is for a layer harness. It is not a model loader.
"""

import hashlib
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl
from torch import nn


@triton.jit
def _read_packed(
    raw,
    ids,
    lut,
    out,
    size,
    rows,
    STRIDE: tl.constexpr,
    INDIRECT: tl.constexpr,
    R: tl.constexpr,
):
    # The physical byte offsets can exceed 2**32 even when the ID fits in int32.
    j = tl.program_id(0) * R + tl.arange(0, R)
    if INDIRECT:
        idx = tl.load(ids + j, mask=j < size, other=0).to(tl.int64)
    else:
        idx = j.to(tl.int64)
    valid = (j < size) & (idx >= 0) & (idx < rows)
    idx = tl.where(valid, idx, 0)
    col = tl.arange(0, 128)
    block = idx[:, None] * STRIDE + (col[None, :] // 32) * (STRIDE // 4)
    scale = tl.load((raw + block).to(tl.pointer_type(tl.float16))).to(tl.float32)
    if STRIDE == 136:
        coeff = tl.load(
            (raw + block + 2 + col[None, :] % 32).to(tl.pointer_type(tl.int8))
        )
    else:
        payload = tl.load(raw + block + 2 + col[None, :] % 16)
        nibble = (payload >> (4 * ((col[None, :] // 16) % 2))) & 15
        coeff = tl.load(lut + nibble.to(tl.int32))
    value = tl.where(valid[:, None], scale * coeff.to(tl.float32), 0.0)
    tl.store(
        out + j[:, None].to(tl.int64) * 128 + col[None, :],
        value,
        mask=j[:, None] < size,
    )


class PackedPLE(nn.Module):
    supports_prefetch = False

    def __init__(self, storage, output_dtype=torch.bfloat16, *, fused=True):
        super().__init__()
        if (
            not storage.is_cuda
            or not storage.is_contiguous()
            or storage.dtype != torch.uint8
            or storage.ndim != 2
            or storage.shape[0] == 0
            or storage.shape[1] not in (136, 72)
            or storage.data_ptr() % 2
        ):
            raise ValueError(
                "Expected an aligned CUDA byte matrix with 136 or 72 bytes per row"
            )
        if output_dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError("Expected a floating point output dtype")
        from gguf.quants import IQ4_NL

        self.register_buffer("storage", storage, persistent=False)
        self.register_buffer(
            "lut",
            torch.tensor(IQ4_NL.kvalues, dtype=torch.int8, device=storage.device),
            persistent=False,
        )
        self.output_dtype, self.fused = output_dtype, fused

    def forward(self, ids):
        if ids.device != self.storage.device or ids.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError("Expected int32 or int64 IDs on the storage device")
        ids = ids.contiguous()
        out = torch.empty((*ids.shape, 128), device=ids.device, dtype=self.output_dtype)
        n = ids.numel()
        if not n:
            return out
        buf = self.storage
        if not self.fused:  # comparison on valid IDs only
            buf = buf.index_select(0, ids.view(-1))
        group = 1 if n <= 512 else 4
        with torch.cuda.device(ids.device):
            _read_packed[(triton.cdiv(n, group),)](
                buf,
                ids,
                self.lut,
                out,
                n,
                buf.shape[0],
                STRIDE=buf.shape[1],
                INDIRECT=self.fused,
                R=group,
                num_warps=1 if group == 1 else 4,
            )
        return out

    def dequantize(self, embeddings, output_dtype):
        return embeddings.to(output_dtype)


def read_header(model_file):
    from gguf import GGUFReader

    g = GGUFReader(str(model_file))
    result = {}
    for field in (
        "ngram_size",
        "heads_per_ngram",
        "eos_token_id",
        "head_offsets",
        "head_vocab_sizes",
        "layer_multipliers",
    ):
        v = g.fields["qwen4exp.ple." + field].contents()
        result[field] = v.tolist() if hasattr(v, "tolist") else v
    return result


def read_table(filename, device="cuda", digest=None):
    """Copy one table in bounded chunks, validate the optional full-file SHA-256."""
    from gguf import GGUFReader

    reader = GGUFReader(str(filename))
    if len(reader.tensors) != 1:
        raise ValueError("Expected the separate PLE file")
    t = reader.tensors[0]
    if (
        t.name != "per_layer_token_embd.weight"
        or len(t.shape) != 2
        or int(t.shape[0]) != 128
    ):
        raise ValueError("Unsupported GGUF tensor")
    kind = t.tensor_type.name
    stride = {"Q8_0": 136, "IQ4_NL": 72}[kind]
    n = int(t.shape[1])
    if n <= 0 or n * stride != int(t.n_bytes):
        raise ValueError("Inconsistent GGUF layout")
    buf = torch.empty((n, stride), device=device, dtype=torch.uint8)
    chunk = torch.empty(min(32 << 20, buf.numel()), pin_memory=True, dtype=torch.uint8)
    view = memoryview(chunk.numpy())
    h = hashlib.sha256()
    with Path(filename).open("rb") as stream:
        h.update(stream.read(int(t.data_offset)))
        dst = buf.view(-1)
        for start in range(0, dst.numel(), len(view)):
            count = min(len(view), dst.numel() - start)
            if stream.readinto(view[:count]) != count:
                raise EOFError("Truncated table")
            h.update(view[:count])
            dst[start : start + count].copy_(chunk[:count], non_blocking=False)
        for tail in iter(lambda: stream.read(1 << 20), b""):
            h.update(tail)
    if digest is not None and digest != h.hexdigest():
        raise ValueError("Table digest mismatch")
    return buf, t.tensor_type, h.hexdigest()


def bind_ngram(header, packed):
    """Use the installed Qwen4 NVIDIA hash and forward methods with GGUF buffers.
    Bypass the distributed HF constructor. Only single-rank inference is supported.
    """
    from vllm.models.qwen4_exp.nvidia.ngram_embedding import Qwen4ExpNGramEmbedding

    class LocalGGUFNGram(Qwen4ExpNGramEmbedding):
        def __init__(self):
            nn.Module.__init__(self)
            self.ngram_size = int(header["ngram_size"])
            self.eos_token_id = int(header["eos_token_id"])
            self.heads_per_ngram = int(header["heads_per_ngram"])
            self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
            self.head_dim = 128
            self.embedding_dim = self.ngram_heads * 128
            self.use_sequence_parallel = False
            self.ngram_embedding = packed
            for name, key in (
                ("layer_multipliers", "layer_multipliers"),
                ("ngram_heads_offsets", "head_offsets"),
                ("ngram_heads_vocab_sizes", "head_vocab_sizes"),
            ):
                data = torch.as_tensor(header[key], dtype=torch.int64)
                if data.ndim != 1 or data.numel() != (
                    self.ngram_size if key == "layer_multipliers" else self.ngram_heads
                ):
                    raise ValueError("Invalid hash metadata")
                self.register_buffer(name, data.to(packed.storage.device))
            spans = np.asarray(header["head_vocab_sizes"], dtype=np.int64)
            pos = np.asarray(header["head_offsets"], dtype=np.int64)
            if (
                np.any(spans <= 0)
                or np.any(pos < 0)
                or np.any(pos > packed.storage.shape[0] - spans)
            ):
                raise ValueError("Invalid PLE vocabulary boundaries")

    return LocalGGUFNGram()
