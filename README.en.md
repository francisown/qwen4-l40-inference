# Qwen4 quantization and GPU operators on one NVIDIA L40

[中文](README.md) · **English** | **[Technical report · 20 pages](reports/Qwen4-L40%20Benchmarks%20and%20Optimization.pdf)** · [中文 PDF](reports/Qwen4-L40测评优化.pdf) · [Detailed results](REPORT.en.md) · [Reproduction guide](REPRODUCE.en.md)

Four deployments of **Qwen4-35B-A3B** ran on one **NVIDIA L40** with 46,068 MiB visible. Separate experiments held weights and traffic fixed to measure CUDA repacking, Triton fusion and scheduling changes.

**The cost of a faster kernel matters.** Repacking 63 expert tensors on GSQ IQ3 used another 8.37 GiB of GPU memory. The target kernel ran in 26.8% less time and service throughput rose 3.93%. For short FP8 requests, changing only vLLM’s scheduling budget cut p95 time to first token (TTFT) from 5.737 to 0.504 seconds.

## 1. Matched before-and-after results

Service tests used eight concurrent requests. Input and output lengths are actual tokens per request, with 1K = 1,024. Throughput counts generated tokens across the GPU per second of wall time, including queueing and prefill.

| Metric (in → out) | Before | After | Change |
| --- | ---: | ---: | ---: |
| CUDA kernel mean · 4K → 128 | 338.5 µs | 247.7 µs | **−26.8%** |
| CUDA service rate · 4K → 128 | 133.4 tok/s | 138.0 tok/s | **+3.93%** |
| Triton single-layer lookup · Q8_0, 8 tokens | 4.134 µs | 1.293 µs | **−68.7%** |
| FP8 service rate · 512 → 512 | 490.1 tok/s | 597.8 tok/s | **+20.3%** |
| FP8 p95 TTFT · 512 → 512 | 5.737 s | 0.504 s | **−91.2%** |
| GSQ IQ3 service rate · 40K → 300 | 28.05 tok/s | 37.25 tok/s | **+32.8%** |

CUDA and FP8 rates are three-run medians. Gains use the median of paired changes, which were 16.9%, 31.3% and 20.3% for FP8. The 40K test compares two median rates. Each experiment has its own baseline. Do not add the gains.

[Run timings](data/batches.csv) · [Request latency](data/latency.csv) · [Layer and long-prompt tests](lab/evidence.json) · [Analysis](tools/analyze.py)

## 2. Baseline deployment performance and quality

### Eight concurrent requests, 512 output tokens each

All four rate columns show aggregate output tok/s. Each configuration had three independent launches. From left to right, each run contained 16, 16, 8 and 8 requests. As a request finished, the client filled its slot until the run ended. Memory is for 512 input tokens.

| Baseline | 512 in | 4K in | 32K in | 60K in | GPU memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| GSQ IQ3 · GSQ-RCO IQ3_XXS | 424.3 | 257.8 | 61.2 | 34.8 | 22.0 GiB |
| Unsloth IQ3 · UD-IQ3_XXS | 409.5 | 258.0 | 63.3 | 36.1 | 24.3 GiB |
| Unsloth Q4 · UD-Q4_K_M | 376.4 | 246.2 | 64.8 | 37.3 | 30.1 GiB |
| Official FP8 | 490.1 | 385.3 | 125.1 | 73.0 | 42.0 GiB |

FP8 delivered higher median throughput than the three GGUF deployments at all four lengths. GSQ IQ3 used roughly 20 GiB less GPU memory on short prompts. Kernel, engine and cache differences all contribute to this comparison.

- **llama.cpp b13084** loads the three GGUF variants directly. Baselines used Q8_0 KV, eight fixed 64K slots and no multi-token prediction.
- **vLLM 0.35.0rc1.dev707** loads the official FP8 Safetensors shards and runs the FP8 expert path. Each request had a 64K limit with NVFP4 KV. MTP-3 proposes up to three draft tokens per step.

A separate test used 300 tokens in and out and a 324K shared pool for GGUF. With MTP off, GSQ IQ3 delivered 410.0 tok/s and FP8 delivered 401.4. With MTP-3, the rates were 429.9 and 436.9. The three-run ranges overlapped. [Matched MTP controls](data/controls.json)

### Separate scored runs

| Baseline | GSM8K math | Strict JSON | Long, strict | Long, fences removed |
| --- | ---: | ---: | ---: | ---: |
| GSQ IQ3 | 191/200 | 85/110 | 12/12 | 12/12 |
| Unsloth IQ3 | 191/200 | 80/110 | 12/12 | 12/12 |
| Unsloth Q4 | 184/200 | 84/110 | 10/12 | 12/12 |
| Official FP8 | 190/200 | 84/110 | 10/12 | 12/12 |

The two IQ3 deployments had identical math totals but disagreed on eight items. Strict JSON requires natural termination and a raw response that parses into the expected object. The 12 long items help identify formatting errors. [Per-item scores and answer hashes](data/quality.csv)

## 3. From Nsight Systems to CUDA and Triton

### CUDA · avoiding repeated expert weight decoding

In a 32K trace with eight concurrent requests, quantized matrix products accounted for 46.8% of cumulative CUDA kernel time. Filtering template arguments for type 21 identified IQ3_S expert weights, with 9,639 calls and 19.3% of the total. The trace includes startup. Shares are rounded independently.

![Share of kernel time at 32K and matched kernel timings at 4K](figures/profile.en.svg)

**Implementation.** On first use, the CUDA path maps the 16 unscaled odd values losslessly into four bits and packs tiles of 128 rows. Prefill loads 128 bits at a time and reconstructs signed values in registers. Decoding and fallback retain the original weights.

**Verification.** All 144 matrix comparisons produced byte-identical FP32 output. A separate 4K test used a 1,024-token microbatch and eight fixed 64K slots. Matching tile width 32 yielded 2,016 calls per path. With profiling off, median TTFT improved by about 155 ms.

**Memory trade-off.** Each copy costs 136 MiB, or 8.37 GiB for 63. In an independent three-way rotation, 34 copies cost 4.52 GiB for 2.44% more throughput. The full 63 gained 3.98%. At microbatch 2,048 with a shared 324K pool, the run ranges overlapped. Repacking stays off by default.

[CUDA layout](cuda/pair4.cuh) · [Dispatch and fallback](cuda/dispatch.cuh) · [Matrix benchmark](cuda/bench.cu) · [Nsight statistics](data/profiles.json) · [Numerical checks](data/micro.csv)

### Triton · fusing auxiliary table lookup and decode

A single kernel reads packed rows, decodes them and writes BF16. Across Q8_0 and IQ4_NL with 8, 512 and 4,096 input tokens, **single-layer lookup time fell 47.4% to 68.7%**. The maximum absolute error was zero over 9,453,568 BF16 elements per format.

A separate projection plugin changed service throughput by −0.47% at 4K and −0.45% at 32K. It remains disabled by default.

[Fused lookup](lab/packed_ple.py) · [Benchmark](lab/bench_ple.py) · [Projection plugin](projection/plugin.py) · [Service results](data/projection_service.csv)

## 4. Engine tuning and mixed traffic

### First text for short FP8 requests

With MTP-3 held fixed, the vLLM step budget fell from 8,192 to 4,096 tokens. Sorting 48 TTFT samples from shortest to longest puts p95 at position 46. The count waiting more than two seconds fell **from six to zero**.

![TTFT distributions for 48 requests per scheduler budget](figures/cdf.en.svg)

With 32K prompts the same change increased median time per output token from 17.49 to 25.77 ms (+47.3%). Evaluate long prompts separately before choosing a budget.

### Completing long GSQ IQ3 requests

Keep the logical batch at 2,048 and MTP off. Increasing the microbatch from 512 to 2,048 cut median completion **from 83.70 to 62.85 seconds** for eight 40K prompts sharing a 324K pool, each generating 300 tokens. Median TTFT was still 29.48 s, making this a background workload.

The pool size differs from actual prompt length. At 300 input tokens per request, eight concurrent requests delivered 399.2 tok/s. A single request with 330,752 input tokens waited 79.79 s for first text. [Capacity probe](data/capacity.json)

### The cost of short-first admission

Each four-second window contained 16 short requests and four long ones, each generating 128 tokens. Compared with allowing one long request at a time, short-first admission raised on-time short answers **from 11/48 to 48/48**. The targets were two seconds to first text and five to completion. Long-request p95 completion grew from 15.11 to 17.86 s.

![The same short request under two admission policies](figures/timeline.en.svg)

[Admission](serving/admission.py) · [Adaptive switching](serving/switching.py) · [Mixed traffic timings](data/traffic.csv)

## 5. Offline verification and GPU replay

Run the following from the repository root with Python 3.10 or newer. Recomputing the stored results uses the standard library and needs no model downloads.

```bash
python -m tools.analyze
python lab/verify_results.py
python -m unittest discover -s tests -v
```

| Goal | Entry points |
| --- | --- |
| Verify weights and revisions | [SHA-256 manifest](data/model_manifest.json) · [Verification script](tools/verify_weights.py) |
| Replay on a GPU | [Environment and launch commands](REPRODUCE.en.md) · [Streaming benchmark](tools/replay.py) · [Operator and long-context experiments](REPRODUCE.en.md#lab) |
| Inspect a workload | [Detailed tables](REPORT.en.md) · [Public data](data/) · [Figure generation](tools/figure.py) |

The models, quantized weights, inference engines and MTP come from upstream projects. This repository implements CUDA repacking and dispatch, Triton kernels, admission policies, benchmarks and analysis. Results cover a single L40, synthetic traffic and the listed evaluation sets.
