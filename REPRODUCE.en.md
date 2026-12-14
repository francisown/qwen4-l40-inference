# Reproducing the Qwen4 experiments

[中文](REPRODUCE.md) · **English**　|　[Full report](REPORT.en.md) · [Project overview](README.en.md)

## 1. Verify the published measurements

Run `python -m tools.analyze`, `python lab/verify_results.py` and `python -m unittest discover -s tests -v` with Python 3.10 or later. These commands use only the standard library. Run `python -m tools.figure` to regenerate the English and Chinese charts.

| Files | What they contain |
|---|---|
| [batches.csv](data/batches.csv) · [latency.csv](data/latency.csv) | The first six columns identify a batch. `wall_s` covers the whole batch. `index` identifies a prompt. Timings are in seconds. GPU memory is sampled during deployment runs and measured after warmup for the paired and selective experiments. |
| [inputs.json.gz](data/inputs.json.gz) | Synthetic token IDs grouped by prompt length and mixed traffic. Single-request tests use the first entries in each group. A 256-token prompt takes the first 256 tokens from the 512 group. |
| [micro.csv](data/micro.csv) · [profiles.json](data/profiles.json) | Per-trial median kernel times, register counts, output SHA256 digests, selected IQ3_S rows from Nsight, and SHA256 digests of the original traces. |
| [startup.json](data/startup.json) | Time to first text in milliseconds for the first warmup request after each restart, with 1,024 input and 12 output tokens. |
| [quality.csv](data/quality.csv) | Per-item scores and answer digests. The deployment tasks ran once. The serial and concurrent sets checked the CUDA variants separately. |
| [traffic.csv](data/traffic.csv) | Arrival times, admission waits, and end-to-end metrics. Each run repeats the same `wall_s` on every row. Use it once per run. The fixed-length workload has no correctness label. |
| [cache.csv](data/cache.csv) · [capacity.json](data/capacity.json) | Paired tests with a changed question, an additional turn, and an edit near the start of a document. The 324K shared-pool measurements are separate. |
| [projection.csv](data/projection.csv) · [projection_service.csv](data/projection_service.csv) | Triton shape screening and three service runs. The plugin switch is the only intended difference between policy and kernel. |
| [controls.json](data/controls.json) | 14 MTP controls by configuration and input length. Request timings, input SHA-256 and engine counters across 42 runs. |
| [Lab records](lab/evidence.json) · [Inputs](lab/cases.json.gz) · [Guide](#lab) | GSQ-RCO IQ3 depth, micro-batches, weight repacking, per-item results, Nsight summaries and two Triton table formats. |

The published records let you recompute timings, aggregate grades, and compare digests. Regrading individual answers or reconstructing FP32 matrices requires the originals. The repository excludes model weights, third-party questions, original answers, long-document tasks, server logs, and binary traces. For GPU experiments, supply the matching models, engines, and their dependencies.

### Weight sources and file verification

Four deployments use three public quantization repositories. On December 13, 2026, the filenames and full SHA-256 digests of 33 FP8 shards and six GGUF files matched the public files. The table identifies reference revisions from the repository listings at verification time. The original checkout revisions were not preserved, and several revisions may share identical weights. Use the [model manifest](data/model_manifest.json) for byte-level identity.

| Deployment | Public repository | Reference revision | Files matched |
| --- | --- | --- | ---: |
| Qwen · FP8 | [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | [`96ea0a8503ca`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/commit/96ea0a8503cae69ab63ba4710bce595e50d2998e) | 33 |
| ISTA-DASLab · GSQ-RCO IQ3 | [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | [`5ad37d0645bf`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/commit/5ad37d0645bfce69cab202c1077fad1243e25bed) | 2 |
| Unsloth · IQ3 / Q4 | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | [`3260a77d6f04`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/commit/3260a77d6f04ad2a5b227b1915b6a1d148140fad) | 4 |

**Local verification**　Run the relevant commands from the repository root. Set each variable to a model directory. Both Unsloth deployments can use the same snapshot root. The script checks repository-relative paths or flat directories. It streams each file, checks its byte count and SHA-256 and returns a nonzero exit code for missing or mismatched files.

```bash
python -m tools.verify_weights fp8 "$FP8_DIR"
python -m tools.verify_weights gsq_iq3 "$GSQ_DIR"
python -m tools.verify_weights ud_iq3 "$UD_IQ3_DIR"
python -m tools.verify_weights ud_q4 "$UD_Q4_DIR"
```

GGUF file digests came from the original benchmark. The FP8 run recorded file sizes, modification times and header hashes. All three matched when full shard hashes were computed on December 12, 2026. The 39-file comparison covers weights only. The manifest separately records configuration, tokenizer and llama-server checksums. The vLLM build was `0.35.0rc1.dev707+g198327ec5`.

### Parameters and quantization names

| Term | Meaning |
| --- | --- |
| GSQ-RCO IQ3 | IQ3_XXS identifies the file recipe. Expert encodings are mixed, with 66 IQ3_S tensors. The auxiliary table uses Q8_0. |
| Unsloth IQ3 / Q4 | UD-IQ3_XXS and UD-Q4_K_M put main weights in shard one. The IQ4_NL tables in shard two have identical hashes. |
| FP8 | A vLLM deployment. NVFP4 describes its KV cache. |
| MTP-3 | Propose up to three tokens per step. Acceptance varies. |
| Batch / micro-batch | llama.cpp `-b` sets logical batch size. `-ub` caps physical batch size. |
| Scheduling budget | vLLM `max_num_batched_tokens` caps total scheduled tokens per step. |
| Fixed slots / shared pool | Baseline and CUDA tests use `-c 524288 --parallel 8 --no-kv-unified`. Capacity, depth and 40K tests use `-c 331776 --parallel 8 --kv-unified`. |

All 110 original JSON prompts and expected answers matched the [lab set](lab/cases.json.gz) in order. In `quality.csv`, `pass` records strict grading and `strip_fences_pass` records grading after removing code fences. Scores of 85/110 and 86/110 from separate launches do not isolate one configuration change.

<a id="cuda-build"></a>

## 2. Build and check the CUDA variants

The target is Linux, one SM89 L40, NVCC 13.0.88, and a shared CUDA build of [llama.cpp](https://github.com/ggml-org/llama.cpp) b13084. Keep the source tree and compiled objects. The builder reads `compile_commands.json` and `link.txt` from a CMake Unix Makefiles build. It verifies four upstream file digests. If they differ, review the source changes and ABI before proceeding. Use the same CUDA toolchain for both builds. Make sure nvcc, shared libraries, and the Python dependencies for gguf-py are available.

```bash
# Set LL to the source tree, MODEL to the first GSQ-RCO IQ3_XXS shard, and NGRAM to its Q8_0 table.
cmake -S "$LL" -B "$LL/build" -G "Unix Makefiles" \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DBUILD_SHARED_LIBS=ON \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build "$LL/build" --target llama-server -j 8
export LD_LIBRARY_PATH="$LL/build/bin:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$LL/gguf-py:${PYTHONPATH:-}"
python cuda/build.py "$LL" "$LL/build"
python cuda/compare.py "$MODEL" > runs-micro.csv
```

Outputs go into a fresh build directory. To rebuild in another directory, pass `--output` to build.py and the matching `--build` to compare.py. The reference and packed targets are microbenchmarks. The full and gate targets are private backend libraries. Select the library only for the service under test. The installed library stays intact.

The comparison script reads offsets for the layer 0 down projection and layer 7 gate matrix from the GGUF. Two routing distributions, seeds 1031 and 1139, input lengths 256/512/1024, six tile widths, and two matrices give 144 pairs. The execution order reverses between seeds. The script compares the raw FP32 output bytes in a temporary directory.

## 3. Launch GSQ-RCO IQ3 and replay the workload

Run one server at a time in the foreground. Wait for readiness, then run the client in a second terminal. Keep the unauthenticated inference service on localhost.

```bash
serve_iq3() {
  "$LL/build/bin/llama-server" -m "$MODEL" --ple "$NGRAM" \
    -ngl 99 -c 524288 --parallel 8 --no-kv-unified -ctk q8_0 -ctv q8_0 \
    -fa on -b 2048 -ub "${UBATCH:-1024}" -t 24 -tb 24 --jinja \
    --reasoning-effort off --host 127.0.0.1 --port 8027 --metrics \
    --cache-ram 0 --no-cache-idle-slots --slot-prompt-similarity 0 \
    --no-context-shift --spec-type none
}
# Installed library
serve_iq3
# Stop the previous server and run one variant at a time.
LD_LIBRARY_PATH="$PWD/build/full:$LD_LIBRARY_PATH" L40_PAIR_GSQ=1 serve_iq3
LD_LIBRARY_PATH="$PWD/build/gate:$LD_LIBRARY_PATH" L40_PAIR_GSQ=1 serve_iq3
```

Look for `L40_PAIR pack` and `L40_PAIR launch` in the service log. The installed, full, and gate configurations should pack 0, 63, and 34 tensors respectively. If the counts differ, check the library actually loaded, upstream build, model type, and free GPU memory. Use one immutable model per process. The backend avoids new copies during graph capture, leaves 3 GiB of headroom at allocation time, and caches at most 66 tensors. Restart with the installed library to revert.

```bash
python -m tools.replay --length 4096 --output 32 --concurrency 1 --count 8
python -m tools.replay --length 4096 --output 128 --concurrency 8 --count 8
```

Add `--save runs/case.json` to record a result. The standalone client makes one warmup request by default. For the formal CUDA protocol, warm the server at 1,024, 512, 256, and 4,096 input tokens in order, with 12 outputs each. Before each single-request batch, warm it once more with eight output tokens. Use `--skip-warmup` if warmup is complete. Match counts and lengths to the batch records.

- **paired** runs stock / pair, then pair / stock, then stock / pair. Stock uses the installed library and pair uses full.
- **selective** starts with stock / pair / pairgate and rotates one position left per run. Pairgate uses gate.
- **deployment** uses the installed library. Set the micro-batch to 512 for gsq_iq3 and 1,024 for gsq_iq3_batch. The gsq_iq3_mtp setup uses 1,024 and replaces `--spec-type none` with `--spec-type draft-mtp --spec-draft-n-max 3`. For ud_iq3 and ud_q4, use the corresponding Unsloth GGUF, its IQ4_NL auxiliary table, and micro-batch 512. The _q8 suffix identifies an auxiliary-table control.

Capture Nsight separately. Run the full library with `L40_PAIR_GSQ=0` and `1` in separate processes. After warmup, trace CUDA Graph nodes for eight concurrent requests, each with 4,096 input and 128 output tokens. In `cuda_gpu_kern_sum`, match quantization type 21, tile width, and instance counts for `mul_mat_q` and `l40_pair_mmq`. Disable profiling for throughput measurements.

<a id="vllm"></a>

## 4. Run vLLM and mixed traffic

The experiments used [vLLM](https://github.com/vllm-project/vllm) 0.35.0rc1.dev707 with a matching Qwen4 FP8 model, configuration, and tokenizer. Check that the local engine supports this model and the options below. The original installation was prepared for this model. The repository does not provision an entire engine environment.

```bash
vllm serve "$FP8" --host 127.0.0.1 --port 8017 --served-model-name qwen \
  --max-model-len 65536 --max-num-seqs 8 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.95 --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 --no-enable-prefix-caching \
  --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
  --generation-config vllm --language-model-only
```

The original setup allowed audited local model code to run. Review the actual model code before adding `--trust-remote-code` if your environment requires it. Set the budget to 8,192 for fp8_base and 4,096 for fp8_policy. Both retain MTP-3 and NVFP4 KV. After the service is ready, run the following commands.

```bash
python -m tools.replay --url http://127.0.0.1:8017 --model qwen \
  --length 512 --output 512 --count 16 --concurrency 8
python -m tools.replay --url http://127.0.0.1:8017 --model qwen --mixed guarded
```

The `--mixed` option overrides fixed-batch settings and schedules 16 short and four long prompts, each generating 128 tokens. Start with direct, one_long, and guarded in that order, then rotate the order for each run. The auto variant explores switching based on recent arrivals. Natural chat used a separate scored task set. The published records support checking deadlines and scores. The standalone client replays fixed-length requests.

## 5. Optional projection plugin

Install with `python -m pip install --no-deps ./projection` in the matching vLLM, PyTorch, and Triton environment. Registration uses the vLLM general_plugins entry point. Set `L40_ENABLE_SKINNY=1` only in the test process. The plugin defaults to its bundled [plans.json](projection/plans.json). Check the service log for `L40_SKINNY` installation records. The internal model imports depend on the tested engine build. Unset the variable and restart to disable the plugin.

Profiling, deployment, paired, selective, and traffic tests have separate baselines. The public code consolidates build paths, command-line options, and error handling. The reported timings come from the formal runs. Later smoke checks with the packaged code only verified library loading and complete responses.

<a id="lab"></a>

## 6. MTP, the shared 324K pool and embedding lookup

Run the commands below from the repository root. For these sweeps, compare three-run median rates. [The verifier](lab/verify_results.py) recomputes throughput from batch wall time, pools request times for nearest-rank p50 and p95, and checks input digests, output lengths, scores and operator timings.

- [Cross-deployment controls](data/controls.json) use the 300-token prompts in [lab/cases.json.gz](lab/cases.json.gz) and the 512, 4,096 and 32,768-token prompts in [inputs.json.gz](data/inputs.json.gz). They have separate baselines from the draft-depth sweep.
- [lab/evidence.json](lab/evidence.json) contains the sweep runs followed by launch settings, backend and weight identifiers, scores and response digests, Nsight summaries and lookup measurements. Each `timings` row holds request index, relative start in seconds, TTFT in seconds, TPOT in milliseconds and completion time in seconds.
- [lab/cases.json.gz](lab/cases.json.gz) contains three sets of synthetic token IDs and 110 strict JSON cases. The quality run allows normal stopping and is independent of the fixed-length tests. Equal scores can hide different errors.

<a id="lab-replay"></a>

### 6.1 GSQ-RCO IQ3 depth and microbatch sweeps

Use an L40 with llama.cpp b13084. Set `SERVER` to llama-server, `MODEL` to the first GSQ-RCO IQ3_XXS shard and `NGRAM` to its Q8_0 auxiliary table. Launch each configuration separately. The example uses micro-batch 512 and MTP-3.

```bash
"$SERVER" -m "$MODEL" --ple "$NGRAM" -ngl 99 -c 331776 --parallel 8 --kv-unified \
  -ctk q8_0 -ctv q8_0 -fa on -b 2048 -ub 512 -t 24 -tb 24 --jinja \
  --reasoning-effort off --host 127.0.0.1 --port 8027 --metrics --cache-ram 0 \
  --no-cache-idle-slots --slot-prompt-similarity 0 --no-context-shift \
  --spec-type draft-mtp --spec-draft-n-max 3
```

- For draft depth replace the last line with `--spec-type none` or `--spec-type draft-mtp --spec-draft-n-max N` for N in 1, 2, 3. Launch order was 2, off, 3, 1. In another terminal at the repository root, run `python lab/replay.py short --output short.jsonl` followed by `python lab/replay.py json --output quality.json`. Choose fresh filenames each time.
- For long inputs disable MTP and screen `-ub` values 512, 1024, 2048 and 4096, with `-b` equal to the larger of 2048 and the micro-batch. Run `python lab/replay.py screen --output screen.jsonl` for 4K input. Also measure the faster of 1024 and 2048 with the full repacking library from the [build guide](#cuda-build). Set `L40_PAIR_GSQ=1` for that server. Leave it unset or zero for stock.
- Run `python lab/replay.py long --output long.jsonl` for three 4K batches followed by three 40K batches. This includes the 4K phase. Avoid running `screen` first on that server. The baseline ran before selection. The fastest 4K candidate and the lower-memory 2048 alternative used separate fresh launches. The table rows correspond to `stock512`, `budget2048` and `verify_stock4096`. After the long run, check short questions with `python lab/replay.py json --output check.json`.
- Each long batch has eight simultaneous requests. Eight 64-token generations warm the server before the first 4K batch. Each short round warms up separately and runs 32 requests with eight workers. Warmups are excluded. Original instrumentation also captured GPU samples, logs and UTF-8 stream integrity. Sampled memory includes cache and engine overhead.

<a id="mtp-controls"></a>

### 6.2 Matched MTP controls across deployments

Use the [GGUF command in section 6.1](#lab-replay) with each model’s first shard and matching table. Unsloth IQ3 and Q4 use IQ4_NL. Launch once with MTP off and once with MTP-3. For FP8, follow [section 4](#vllm) with a budget of 8192. Keep `--speculative-config` for MTP-3 and remove the entire option to disable it. Suffixes such as `.300` and `.512` are actual input lengths.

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

These commands reproduce the load and timing. Collect memory and engine counters separately.

<a id="lookup"></a>

### 6.3 Single-layer Triton validation in vLLM

[lab/packed_ple.py](lab/packed_ple.py) reads n-gram metadata from the main file and loads `per_layer_token_embd.weight` as a packed byte table. A Triton kernel fuses gather, unpacking and dequantization with 64-bit offsets. Use an idle GPU, llama.cpp b13084's gguf-py and a vLLM build with `vllm.models.qwen4_exp.nvidia.ngram_embedding`. See [lab/evidence.json](lab/evidence.json) for recorded versions.

Set `LL` to the llama.cpp source directory. The smoke test uses a small synthetic table. The full command needs enough device memory for the entire table and workspace.

```bash
export PYTHONPATH="$LL/gguf-py:$PYTHONPATH"
python lab/bench_ple.py --smoke
python lab/bench_ple.py --model "$MODEL" --table "$NGRAM" --output ple.json
```

For Unsloth use the first shard for `MODEL` and the matching IQ4_NL table shard for `NGRAM`. Use `--sha256` to verify the table file. The benchmark reuses vLLM’s `compute_ngram_ids` and `forward`, bypasses distributed initialization and substitutes a custom lookup module. CPU and GPU indices must match, and BF16 outputs are checked against gguf-py.

The staged path gathers packed rows with `index_select`, then runs a decoder. The fused path reads the same rows directly. CUDA Graph replay uses 16 input sets and 16 paired measurements in alternating order. Short workloads may hit GPU cache. Timing excludes row-ID computation, loading and other model layers.
