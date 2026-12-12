# Single-GPU L40 experiments

[中文](README.md) · **English** · [Report](../REPORT.en.md) · [Reproduction guide](../REPRODUCE.en.md)

## 1. Check the published results

Keep the repository layout intact. From the repository root, run `cd lab` and then `python verify_results.py` with Python 3.10 or later. The verifier uses only the standard library. It recalculates output tokens per second from batch wall time, checks input digests and error counters, pools request latencies using nearest-rank percentiles and verifies quality scores and operator timings.

- [Cross-deployment controls](../data/controls.json) use the 300-token prompts in `cases.json.gz` and the 512, 4,096 and 32,768-token prompts in [inputs.json.gz](../data/inputs.json.gz). They have separate baselines from the draft-depth sweep.
- `evidence.json` contains the sweep runs followed by launch settings, backend and weight identifiers, scores and response digests, Nsight summaries and lookup measurements. Each `timings` row holds request index, relative start in seconds, TTFT in seconds, TPOT in milliseconds and completion time in seconds.
- `cases.json.gz` contains three sets of synthetic token IDs and 110 strict JSON cases. The quality run allows normal stopping and is independent of the fixed-length tests. Equal scores can hide different errors.

## 2. Replay llama.cpp workloads

Use an L40 with llama.cpp b13084. Set `SERVER` to llama-server, `MODEL` to the first GSQ-RCO IQ3_XXS shard and `NGRAM` to its Q8_0 auxiliary table. Launch each configuration separately. The example uses micro-batch 512 and MTP-3.

```bash
"$SERVER" -m "$MODEL" --ple "$NGRAM" -ngl 99 -c 331776 --parallel 8 --kv-unified \
  -ctk q8_0 -ctv q8_0 -fa on -b 2048 -ub 512 -t 24 -tb 24 --jinja \
  --reasoning-effort off --host 127.0.0.1 --port 8027 --metrics --cache-ram 0 \
  --no-cache-idle-slots --slot-prompt-similarity 0 --no-context-shift \
  --spec-type draft-mtp --spec-draft-n-max 3
```

- For draft depth replace the last line with `--spec-type none` or `--spec-type draft-mtp --spec-draft-n-max N` for N in 1, 2, 3. Launch order was 2, off, 3, 1. In another terminal inside `lab`, run `python replay.py short --output short.jsonl` followed by `python replay.py json --output quality.json`. Choose fresh filenames each time.
- For long inputs disable MTP and screen `-ub` values 512, 1024, 2048 and 4096, with `-b` equal to the larger of 2048 and the micro-batch. Run `python replay.py screen --output screen.jsonl` for 4K input. Also measure the faster of 1024 and 2048 with the full repacking library from the [build guide](../REPRODUCE.en.md). Set `L40_PAIR_GSQ=1` for that server. Leave it unset or zero for stock.
- Run `python replay.py long --output long.jsonl` for three 4K batches followed by three 40K batches. This includes the 4K phase. Avoid running `screen` first on that server. The baseline ran before selection. The fastest 4K candidate and the lower-memory 2048 alternative used separate fresh launches. The table rows correspond to `stock512`, `budget2048` and `verify_stock4096`. After the long run, check short questions with `python replay.py json --output check.json`.
- Each long batch has eight simultaneous requests. Eight 64-token generations warm the server before the first 4K batch. Each short round warms up separately and runs 32 requests with eight workers. Warmups are excluded. Original instrumentation also captured GPU samples, logs and UTF-8 stream integrity. Sampled memory includes cache and engine overhead.

## 3. Cross-deployment MTP controls

Use the GGUF command above with each model’s first shard and matching table. Unsloth IQ3 and Q4 use IQ4_NL. Launch once with MTP off and once with MTP-3. For FP8, follow section 4 of the [main guide](../REPRODUCE.en.md) with a budget of 8192. Keep `--speculative-config` for MTP-3 and remove the entire option to disable it. Suffixes such as `.300` and `.512` are actual input lengths.

Run each relevant workload three times from the repository root. The first command targets llama.cpp and the remaining commands target vLLM. The warmup batch uses eight 64-token generations outside the timed interval.

```bash
python -m tools.replay --length 300 --output 300 --concurrency 8 --count 32 --warmup-batch
python -m tools.replay --url http://127.0.0.1:8017 --model qwen --length 300 --output 300 --concurrency 8 --count 32 --warmup-batch
for length in 512 4096 32768; do
  count=16
  if [ "$length" = 32768 ]; then count=8; fi
  python -m tools.replay --url http://127.0.0.1:8017 --model qwen --length "$length" \
    --output 512 --concurrency 8 --count "$count" --warmup-batch
done
```

These commands reproduce the load and timing. Collect memory and engine counters separately. Return to the `lab` directory for the next section.

## 4. Check the vLLM embedding layer

`packed_ple.py` reads n-gram metadata from the main file and loads `per_layer_token_embd.weight` as a packed byte table. A Triton kernel fuses gather, unpacking and dequantization with 64-bit offsets. Use an idle GPU, llama.cpp b13084's gguf-py and a vLLM build with `vllm.models.qwen4_exp.nvidia.ngram_embedding`. See `evidence.json` for recorded versions.

Set `LL` to the llama.cpp source directory. The smoke test uses a small synthetic table. The full command needs enough device memory for the entire table and workspace.

```bash
export PYTHONPATH="$LL/gguf-py:$PYTHONPATH"
python bench_ple.py --smoke
python bench_ple.py --model "$MODEL" --table "$NGRAM" --output ple.json
```

For Unsloth use the first shard for `MODEL` and the matching IQ4_NL table shard for `NGRAM`. Use `--sha256` to verify the table file. The benchmark reuses vLLM’s `compute_ngram_ids` and `forward`, bypasses distributed initialization and substitutes a custom lookup module. CPU and GPU indices must match, and BF16 outputs are checked against gguf-py.

The staged path gathers packed rows with `index_select`, then runs a decoder. The fused path reads the same rows directly. CUDA Graph replay uses 16 input sets and 16 paired measurements in alternating order. Short workloads may hit GPU cache. Timing excludes row-ID computation, loading and other model layers. The layer benchmark leaves full GGUF loading, expert projections, MTP and end-to-end serving unverified.
