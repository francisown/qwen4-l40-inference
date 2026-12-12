"""Run on an idle L40. Time only the PLE lookup, excluding ID calculation and model loading."""

import argparse
import gc
import hashlib
import json
import statistics
import subprocess
import time
from pathlib import Path

base = Path(__file__).resolve().parent


def bench(mod, groups):
    """Same graph length, same IDs and decode path, with vs without intermediate gather."""
    graphs = {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for opt in [False, True]:
            mod.fused = opt
            for j in range(8):
                mod(groups[j])
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                for a in groups:
                    last = mod(a)
            graphs[opt] = (g, last)
            g.replay()
        stream.synchronize()
        assert torch.equal(graphs[True][1], graphs[False][1])
        for _ in range(8):
            for opt in [True, False]:
                graphs[opt][0].replay()
        stream.synchronize()
        values = {False: [], True: []}
        for k in range(16):
            for mode in [False, True] if k % 2 == 0 else [True, False]:
                g = graphs[mode][0]
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                repeat = 25 if groups[0].shape[0] <= 512 else 5
                start.record()
                for _ in range(repeat):
                    g.replay()
                end.record()
                end.synchronize()
                values[mode].append(
                    start.elapsed_time(end) * 1000 / len(groups) / repeat
                )
    med = [statistics.median(values[x]) for x in [False, True]]
    return {
        "tokens": groups[0].shape[0],
        "rows_per_token": 16,
        "inputs": len(groups),
        "staged_us": med[0],
        "fused_us": med[1],
        "us_staged": values[False],
        "us_fused": values[True],
        "latency_drop_pct": 100 * (1 - med[1] / med[0]),
        "wins": sum(x < y for x, y in zip(values[True], values[False])),
    }


def run_case(buf, kind, header, smoke):
    mod = PackedPLE(buf)
    n = len(buf)
    rng = np.random.default_rng(20261212)
    probes = np.array(
        [0, n - 1, 0, n // 2, 1, 2]
        + [a for a in [31, 32, 63, 128, 16777217, 65000000, 150000000] if a < n]
        + [
            int((2**j) // buf.shape[1] + x)
            for j in range(31, 35)
            for x in [-1, 0, 1]
            if 0 <= (2**j) // buf.shape[1] + x < n
        ],
        dtype=np.int64,
    )
    probes = np.concatenate((probes, rng.integers(0, n, 1024, dtype=np.int64)))
    count = 0

    def reference(ids):
        # A separate gguf-py CPU decoder receives the selected raw byte records.
        raw = buf.index_select(0, ids.reshape(-1)).cpu().numpy()
        cpu = dequantize(raw, kind)
        return torch.from_numpy(cpu).view(*ids.shape, 128)

    for arr in [probes[:1], probes[:127], probes]:
        ids = torch.from_numpy(arr).cuda()
        ref = reference(ids)
        for dtype in [torch.float32, torch.bfloat16]:
            mod.output_dtype = dtype
            for opt in [False, True]:
                mod.fused = opt
                out = mod(ids).cpu()
                torch.testing.assert_close(out, ref.to(dtype), atol=0, rtol=0)
        count += len(arr)
    assert (
        not mod(torch.tensor([-1, n], dtype=torch.int32, device="cuda"))
        .count_nonzero()
        .item()
    )
    assert mod(torch.empty((0, 16), dtype=torch.long, device="cuda")).shape == (
        0,
        16,
        128,
    )
    print("PROBE_OK", kind, n, count, flush=True)
    layer = bind_ngram(header, mod)
    timings = []
    sizes = []
    for nt in [8, 512] if smoke else [8, 512, 4096]:
        context = torch.full((8, 2), int(header["eos_token_id"]), dtype=torch.long)
        context[1] = torch.tensor([7, 9])
        context[-1] = torch.tensor([112, header["eos_token_id"]])
        starts = torch.arange(0, nt + 1, nt // 8, dtype=torch.int32)
        inp = torch.from_numpy(rng.integers(1, 185000, nt, dtype=np.int32))
        if nt >= 512:
            inp[3] = header["eos_token_id"]
        native = layer.compute_ngram_ids(*[v.cuda() for v in (inp, starts, context)])
        # Compute expected IDs with the stock vLLM CPU implementation.
        for name in [
            "layer_multipliers",
            "ngram_heads_offsets",
            "ngram_heads_vocab_sizes",
        ]:
            setattr(layer, name, getattr(layer, name).cpu())
        cpu = layer.compute_ngram_ids(inp, starts, context)
        for name in [
            "layer_multipliers",
            "ngram_heads_offsets",
            "ngram_heads_vocab_sizes",
        ]:
            setattr(layer, name, getattr(layer, name).cuda())
        torch.testing.assert_close(native.cpu(), cpu, rtol=0, atol=0)
        ref = reference(native).flatten(-2).bfloat16()
        mod.output_dtype = torch.bfloat16
        for opt in (False, True):
            mod.fused = opt
            actual = layer(None, inp.cuda(), starts.cuda(), context.cuda())
            assert actual.shape == (nt, 2048)
            torch.testing.assert_close(actual.cpu(), ref, rtol=0, atol=0)
        print("NATIVE_FORWARD_OK", nt, kind, "rows", native.numel(), flush=True)
        sizes.append(
            {
                "tokens": nt,
                "indices": native.numel(),
                "output_elements": actual.numel(),
                "max_abs_error": 0,
            }
        )
        if not smoke:
            groups = [native]
            starts_gpu = starts.cuda()
            ctx_gpu = context.cuda()
            for _ in range(15):
                x = torch.from_numpy(rng.integers(1, 185000, nt, dtype=np.int32)).cuda()
                groups.append(layer.compute_ngram_ids(x, starts_gpu, ctx_gpu))
            torch.cuda.synchronize()
            item = bench(mod, groups)
            timings.append(item)
            print(
                "KERNEL_US",
                kind,
                nt,
                round(item["staged_us"], 3),
                round(item["fused_us"], 3),
                round(item["latency_drop_pct"], 2),
                item["wins"],
                flush=True,
            )
    return {
        "shape": list(buf.shape),
        "bytes": buf.numel(),
        "probes": count,
        "validation": sizes,
        "timings": timings,
    }


def main():
    global torch, np, PackedPLE, bind_ngram, dequantize
    import importlib.metadata

    import numpy as np
    import torch
    import triton
    from gguf import GGMLQuantizationType as QT
    from gguf.quants import dequantize

    from packed_ple import PackedPLE, bind_ngram, read_header, read_table

    config = {
        "eos_token_id": 248044,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "layer_multipliers": [23703573157769, 20109073645365, 8052911324071],
    }
    torch.manual_seed(20261212)
    print("START_TESTS", time.ctime(), torch.cuda.get_device_name(), flush=True)
    with torch.inference_mode():
        for fmt, stride in [(QT.Q8_0, 136), (QT.IQ4_NL, 72)]:
            trial = torch.randint(
                0, 256, (256, stride), dtype=torch.uint8, device="cuda"
            )
            trial[:, :: stride // 4] = 0
            trial[:, 1 :: stride // 4] = 56
            cfg = dict(
                config,
                head_offsets=[x * 16 for x in range(16)],
                head_vocab_sizes=[16] * 16,
            )
            run_case(trial, fmt, cfg, True)
        if args.smoke:
            return
        arm = args.table.stem
        filename = args.table
        header = read_header(args.model)
        expected = args.sha256
        print("LOAD_TABLE", arm, time.ctime(), flush=True)
        buf, fmt, h = read_table(filename, digest=expected)
        print("LOADED", arm, time.ctime(), fmt.name, buf.shape, flush=True)
        item = run_case(buf, fmt, header, False)
        item.update(
            arm=arm,
            fmt=fmt.name,
            table_sha256=h,
            header=header,
            torch=torch.__version__,
            triton=triton.__version__,
            vllm=importlib.metadata.version("vllm"),
            device=torch.cuda.get_device_name(),
            src_sha256=hashlib.sha256(
                (base / "packed_ple.py").read_bytes()
            ).hexdigest(),
        )
        with args.output.open("x", encoding="utf8") as handle:
            json.dump(item, handle, indent=2)
        del buf
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", type=Path, help="First Qwen4 GGUF file containing the hash metadata"
    )
    parser.add_argument(
        "--table",
        type=Path,
        help="Separate GGUF with one per_layer_token_embd.weight tensor",
    )
    parser.add_argument("--sha256", help="Expected SHA-256 for the table file")
    parser.add_argument("--output", type=Path, default=Path("bench.json"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not args.smoke and (not args.model or not args.table):
        parser.error("Specify --model and --table or pass --smoke")
    if not args.smoke and args.output.exists():
        parser.error("Use a new output path")
    if subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    ).strip():
        raise SystemExit("Run the benchmark on an idle GPU")
    main()
