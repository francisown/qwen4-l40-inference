# Qwen4 inference on a single NVIDIA L40

[中文](README.md) · **English**　|　[**English PDF**](reports/Qwen4-L40.en.pdf) · [Full report](REPORT.en.md) · [Reproduction guide](REPRODUCE.en.md) · [Data](data/)

**One-minute summary**

This study compares four quantized Qwen4-35B-A3B deployments on **one NVIDIA L40 (46,068 MiB)**. Separate tests hold weights and workload fixed to measure engine tuning, CUDA weight repacking and request scheduling. The three service comparisons below use **eight concurrent requests and synthetic prompts**. Gains cannot be added.

- **Background documents**　Raising the GSQ-RCO IQ3 (IQ3_XXS) micro-batch from 512 to 2,048 at 40K in and 300 out raised throughput **32.8%** and cut median completion from 83.70 to 62.85 s. Median time to first text fell from 40.26 to **29.48 s**, still better suited to background work.
- **Interactive replies**　With MTP-3 enabled, reducing the FP8 scheduling budget from 8,192 to 4,096 tokens per step lifted throughput **20.3%** at 512 in and 512 out. The 95th percentile of time to first token (p95 TTFT) fell from 5.737 to **0.504 s**. At 32K input, the median time per subsequent token rose **47.3%**.
- **Kernel engineering**　A custom CUDA layout for IQ3_S expert weights cut mean target kernel time **26.8%** and raised service throughput **3.93%** at 4K in and 128 out. A separate Triton lookup reduced operator time **47.4%–68.7%** in one embedding layer. Its service impact remains unmeasured.

**Reading the results**　p50 is the median. To read p95 TTFT, sort the waits for first text within a run and take the value at the 95th percentile. Strict JSON requires a normal stop and an unedited response that parses to the expected object.

**Reference commits**　[Qwen `96ea0a8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/commit/96ea0a8503cae69ab63ba4710bce595e50d2998e) · [ISTA-DASLab `5ad37d0`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/commit/5ad37d0645bfce69cab202c1077fad1243e25bed) · [Unsloth `3260a77`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/commit/3260a77d6f04ad2a5b227b1915b6a1d148140fad). All 39 measured weight files match the public SHA-256 values. See the [reproduction guide](REPRODUCE.en.md) and [file manifest](data/model_manifest.json).

## 1. Baseline performance across four quantized deployments

**Setup**　Qwen4-35B-A3B on one L40. Baseline GGUF deployments used llama.cpp b13084 with Q8_0 KV and a 512K pool split into eight fixed 64K slots. FP8 used vLLM 0.35.0rc1.dev707 with NVFP4 KV, a 64K limit per request and up to eight sequences. Capacity, draft-depth and 300-token GGUF tests used a separate **shared 324K pool**. 1K = 1,024 tokens.

**Reading the tables**　Concurrency eight means up to eight requests in flight. Each completion frees a slot for the next request until the run is fully dispatched. Each baseline used three fresh launches with 512 output tokens per request. At 512, 4K, 32K and 60K input, each eight-way run used 16, 16, 8 and 8 requests. Serial runs used 8, 6, 4 and 3.

The tables report output throughput at concurrency eight and one. Each request generates 512 tokens. Columns indicate the actual prompt length, with 1K equal to 1,024 tokens. Throughput divides total output tokens by batch wall time, including prompt processing.

### Aggregate throughput at concurrency eight (tok/s)

| Baseline | 512 in | 4K in | 32K in | 60K in |
| --- | ---: | ---: | ---: | ---: |
| GSQ-RCO IQ3 | 424.3 | 257.8 | 61.2 | 34.8 |
| Unsloth IQ3 | 409.5 | 258.0 | 63.3 | 36.1 |
| Unsloth Q4 | 376.4 | 246.2 | 64.8 | 37.3 |
| FP8 | 490.1 | 385.3 | 125.1 | 73.0 |

**Baseline comparison** &nbsp; FP8 led at all four lengths. At 512 tokens, GSQ-RCO IQ3 delivered 12.7% more throughput than Unsloth Q4. At 60K, Unsloth Q4 led GSQ-RCO IQ3 by 7.4%. These gaps reflect different deployments.

Cross-deployment gaps use unrounded median rates. At 512 input tokens FP8 ranged from 455.3 to 496.8 tok/s over three starts and GSQ-RCO IQ3 from 420.7 to 425.0.

### Single-request throughput (tok/s)

| Baseline | 512 in | 4K in | 32K in | 60K in |
| --- | ---: | ---: | ---: | ---: |
| GSQ-RCO IQ3 | 128.4 | 106.9 | 49.7 | 32.2 |
| Unsloth IQ3 | 121.6 | 103.0 | 49.8 | 32.9 |
| Unsloth Q4 | 114.9 | 98.6 | 50.4 | 33.7 |
| FP8 | 162.8 | 145.5 | 84.0 | 58.3 |

At concurrency one, FP8 throughput exceeded GSQ-RCO IQ3 by 26.8% at 512 input tokens and 68.9% at 32K.

All three GGUF baselines used llama.cpp with MTP disabled. The FP8 baseline used vLLM with MTP-3 enabled. Differences in engines, auxiliary tables and cache formats also affect the ranking. NVFP4 applies to the FP8 deployment’s KV cache. The tests did not cover FP4 weights or a full BF16 model.

### Baseline answer quality

Cells report correct answers, with the size of each test set in the header. Quality tests ran sequentially, separate from the fixed-length performance tests.

| Baseline | Math (200) | Strict JSON (110) | Strict long text (12) |
| --- | ---: | ---: | ---: |
| GSQ-RCO IQ3 | 191 | 85 | 12 |
| Unsloth IQ3 | 191 | 80 | 12 |
| Unsloth Q4 | 184 | 84 | 10 |
| FP8 | 190 | 84 | 10 |

Both IQ3 deployments scored 191/200 in math. GSQ-RCO IQ3 passed five more strict JSON cases. In table order, strict long-document scores were **12, 12, 10 and 10**. Removing Markdown code fences raised all four to **12/12**. Twelve items cannot establish general long-context quality.

<details>
<summary>Baseline time to first text, completion time and GPU memory</summary>

Each request had 512 input and 512 output tokens at concurrency eight. TTFT measures the time from submission to the first nonempty text chunk. Completion time ends when the response finishes. p95 denotes the 95th percentile. GPU memory is the median sampled service usage across three runs, including caches.

| Baseline | GPU memory (GiB) | Median TTFT (s) | p95 TTFT (s) | Median finish (s) |
| --- | ---: | ---: | ---: | ---: |
| GSQ-RCO IQ3 | 22.0 | 0.83 | 1.13 | 9.62 |
| Unsloth IQ3 | 24.3 | 0.80 | 1.03 | 10.02 |
| Unsloth Q4 | 30.1 | 0.79 | 0.99 | 10.83 |
| FP8 | 42.0 | 0.50 | 5.74 | 6.91 |

FP8 had the lowest median TTFT but the highest p95 TTFT at **5.74 s**. GSQ-RCO IQ3 recorded a p95 TTFT of **1.13 s** and the lowest memory usage. Section 2 reports tail latency after tuning the FP8 scheduling budget.

</details>

[Batch records](data/batches.csv) · [Request timings](data/latency.csv) · [Per-item scores](data/quality.csv)

### Which deployment leads with MTP-3 enabled on all four?

Multi-token prediction (MTP) proposes tokens for the main model to verify. MTP-3 proposes up to three per step. The number accepted, verification cost and scheduling all affect speed. All four deployments ran MTP-3 in their respective engines.

Each run replayed the same 32 prompts at concurrency eight with 300 input and 300 output tokens each. Each row changes only MTP within one deployment. GGUF used a shared 324K pool in llama.cpp. FP8 used a 64K per-request limit in vLLM.

| Deployment | MTP off (tok/s) | MTP-3 (tok/s) | Change | p95 TTFT, off → on (s) |
| --- | ---: | ---: | ---: | ---: |
| GSQ-RCO IQ3 | 410.0 | 429.9 | +4.9% | 0.730 → 0.787 |
| Unsloth IQ3 | 379.9 | 416.4 | +9.6% | 0.839 → 0.902 |
| Unsloth Q4 | 360.5 | 394.8 | +9.5% | 0.694 → 0.900 |
| FP8 | 401.4 | 436.9 | +8.9% | 0.235 → 2.749 |

**GSQ-RCO IQ3 had the highest median throughput with MTP off. With MTP-3, FP8 led by about 1.6% on the median.** Three-run ranges overlapped at 432.9–443.3 tok/s for FP8 and 428.5–441.9 for GSQ-RCO IQ3. The ranking may vary. All four saw higher p95 TTFT, up 2.51 s for FP8.

FP8 used concurrency eight and 512 output tokens. At 512, 4K and 32K inputs the three workloads used 16, 16 and 8 requests per run. MTP-3 changed rates by **+13.9%, +17.8% and −3.2%**. At 32K, MTP-3 yielded 124.0 tok/s against 128.1 off. With MTP off, FP8 still exceeded the original 61.2 for GSQ-RCO IQ3. Engine, weights and cache all differ.

The [matched controls](data/controls.json) use three warm runs per configuration on one server launch. Changes compare median rates. Latencies use nearest-rank percentiles across all three runs.

## 2. Before and after tuning with the same weights and workload

The deployment tuning tables use concurrency eight and 512 output tokens per request. Both GSQ-RCO IQ3 rows use the same baseline of micro-batch 512 with MTP off. The FP8 baseline schedules up to 8,192 tokens per step.

For these 512-output tests, throughput values are medians over three runs. Percentage changes are calculated within each paired run and then summarized by their median. For FP8 at 512 input tokens the three gains were 16.9%, 31.3% and 20.3%, giving **20.3%**. Dividing two throughput medians can yield a different figure.

### GSQ-RCO IQ3 micro-batching and speculative decoding

All three configurations use the same **GSQ-RCO IQ3_XXS** weights and upstream llama.cpp CUDA library. The baseline uses micro-batch 512 with MTP off. The second configuration increases only the micro-batch to 1,024. The third adds upstream MTP-3 at the same micro-batch size.

**Aggregate throughput at concurrency eight (tok/s), 512 output tokens per request**

| GSQ-RCO IQ3 | 512 in | 4K in | 32K in | 60K in |
| --- | ---: | ---: | ---: | ---: |
| Original | 424.3 | 257.8 | 61.2 | 34.8 |
| Larger batch | 427.6 | 272.1 | 68.9 | 40.1 |
| Larger batch with MTP | 449.1 | 269.4 | 70.8 | 41.2 |

Relative to the original, **increasing the micro-batch alone** raised throughput by **0.6%, 5.8%, 12.5% and 15.4%** at 512, 4K, 32K and 60K. **Increasing the micro-batch and enabling MTP** yielded **5.7%, 4.5%, 15.6% and 18.5%** at the same lengths. Both settings fell below the baseline in one of three runs at 512 input tokens.

At concurrency one with 512 tokens in and 512 out, the larger batch with MTP raised throughput from 128.4 to 218.1 tok/s, a **69.9%** gain. Correct answers fell from 191 to 189 in a separate 200-question math test.

<details>
<summary>GSQ-RCO IQ3 latency, throughput and memory at concurrency one and eight</summary>

### Short prompt, one request, 512 in and 512 out

| Metric | Original | Larger batch | Larger batch with MTP |
| --- | ---: | ---: | ---: |
| Throughput (tok/s) | 128.4 | 128.3 | 218.1 |
| Median TTFT (ms) | 130 | 131 | 138 |
| p95 TTFT (ms) | 136 | 135 | 144 |
| Median TPOT (ms) | 7.53 | 7.55 | 4.42 |
| Median finish (s) | 3.985 | 3.990 | 2.398 |
| p95 finish (s) | 4.01 | 4.05 | 2.79 |
| GPU memory (GiB) | 22.0 | 22.8 | 25.6 |

**Throughput rose 69.9% and median completion time fell by about 39.8% versus the baseline.** The larger micro-batch alone changed throughput by -0.1%. Upstream MTP-3 accounted for most of the gain. Median TTFT increased by about 8 ms and GPU memory by 3.6 GiB.

### Long prompts, eight concurrent requests, 32K in and 512 out

| Metric | Original | Larger batch | Larger batch with MTP |
| --- | ---: | ---: | ---: |
| Throughput (tok/s) | 61.2 | 68.9 | 70.8 |
| Median TTFT (s) | 26.24 | 22.40 | 24.21 |
| p95 TTFT (s) | 51.98 | 44.48 | 48.65 |
| Median TPOT (ms) | 65.67 | 60.36 | 52.45 |
| Median finish (s) | 65.93 | 58.54 | 56.03 |
| p95 finish (s) | 66.87 | 59.45 | 58.24 |
| GPU memory (GiB) | 22.0 | 22.9 | 25.7 |

**Increasing the micro-batch alone raised throughput 12.5% and cut median TTFT by 3.84 s.** With both changes, throughput rose **15.6%** and median completion time fell 15.0% relative to the original. Enabling MTP delayed first text by about 1.8 s compared with the larger batch alone.

</details>

### vLLM scheduling budget for FP8

The only change was a reduction in vLLM’s `max_num_batched_tokens` from 8,192 to 4,096. Both configurations used identical FP8 weights, a 64K context limit, eight running sequences, MTP-3 and NVFP4 KV cache.

**Aggregate throughput at concurrency eight (tok/s), 512 output tokens per request**

| FP8 setting | 512 in | 4K in | 32K in | 60K in |
| --- | ---: | ---: | ---: | ---: |
| Original budget 8,192 | 490.1 | 385.3 | 125.1 | 73.0 |
| Budget 4,096 | 597.8 | 420.8 | 129.5 | 79.2 |

**Throughput gains varied with prompt length.** The gains were **20.3%** at 512, **9.2%** at 4K, **3.5%** at 32K and **7.3%** at 60K. At 32K, median time per subsequent token increased 47.3%.

<details>
<summary>FP8 time to first text, time per output token and completion time</summary>

### Short prompts, eight concurrent requests, 512 in and 512 out

| Metric | Original budget 8,192 | Budget 4,096 |
| --- | ---: | ---: |
| Throughput (tok/s) | 490.1 | 597.8 |
| Median TTFT (ms) | 496 | 290 |
| p95 TTFT (ms) | 5737 | 504 |
| Median TPOT (ms) | 12.60 | 12.26 |
| Median finish (s) | 6.91 | 6.59 |
| p95 finish (s) | 11.89 | 7.99 |
| GPU memory (GiB) | 42.0 | 42.7 |

**Throughput rose 20.3%, p95 TTFT fell 91.2% and p95 completion time fell 32.8%.** Two requests per run waited over two seconds for first text before tuning. None did after tuning.

Tables show three-run median rates. Gains use the median of changes within each round before rounding. Dividing displayed rates can give a different result. For example, 490.1 to 597.8 gives about +22.0% by direct division and **+20.3%** using paired runs.

### Long prompts, eight concurrent requests, 32K in and 512 out

| Metric | Original budget 8,192 | Budget 4,096 |
| --- | ---: | ---: |
| Throughput (tok/s) | 125.1 | 129.5 |
| Median TTFT (s) | 11.35 | 11.81 |
| p95 TTFT (s) | 27.68 | 27.55 |
| Median TPOT (ms) | 17.49 | 25.77 |
| Median finish (s) | 24.97 | 27.60 |
| p95 finish (s) | 32.73 | 31.60 |
| GPU memory (GiB) | 42.3 | 42.7 |

**Throughput increased 3.5%, but median time per subsequent token increased 47.3%.** Median completion time grew 10.6%, from 24.97 to 27.60 s. The smaller budget increased total output at the cost of a longer wait for the typical reply.

</details>

<details>
<summary>Auxiliary table substitutions for Unsloth IQ3 and Q4</summary>

Only the auxiliary table changes within each row. Weights stay fixed. Each request generates 512 tokens at micro-batch 512. The two rate columns report aggregate tok/s.

| Deployment | Input | Concurrency | Original IQ4_NL | With Q8_0 |
| --- | ---: | ---: | ---: | ---: |
| Unsloth IQ3 | 512 | 1 | 121.57 | 121.49 |
| Unsloth IQ3 | 4K | 8 | 258.04 | 256.86 |
| Unsloth Q4 | 512 | 1 | 114.93 | 114.63 |
| Unsloth Q4 | 4K | 8 | 246.17 | 245.45 |

**The substitution showed no throughput benefit.** All four throughput medians declined by less than 0.5%. There were no separate quality scores for these runs.

</details>

### Eight 40K prompts with 300 output tokens each

GSQ-RCO IQ3 ran stock kernels with a shared 324K pool and logical batch 2,048. MTP and prefix reuse were off. Each setting used one launch and three runs of eight requests.

| Micro-batch | Total tok/s | TTFT p50 (s) | TTFT p95 (s) | Finish p50 (s) |
| --- | ---: | ---: | ---: | ---: |
| 512 | 28.05 | 40.26 | 79.45 | 83.70 |
| 2048 | 37.25 | 29.48 | 58.33 | 62.85 |

**Throughput rose 32.8% and median finish time fell 24.9%.** Changes compare three-run medians. Extra memory was about 7.3 GiB. Both settings scored 86/110 on the same short cases and produced identical response hashes.

## 3. CUDA weight loading and fused Triton lookup

The baseline uses the installed upstream library. The alternative repacks expert weights and loads them through a custom CUDA path. Both use micro-batch 1,024 with MTP and prefix caching off. This comparison is independent of section 2. The gains cannot be added.

The `IQ3_XXS` file contains 66 expert tensors stored as `IQ3_S`. The new path encodes the 16 signed values before scaling in four bits and uses 128-bit loads during matrix multiplication. FP32 outputs matched byte for byte across 144 matrix tests.

With 4K input tokens, 128 output tokens and eight concurrent requests, Nsight Systems recorded 2,016 matched calls per configuration. Mean kernel time fell from 338.5 to 247.7 µs, a **26.8% reduction**. With profiling off, service throughput rose from 133.4 to 138.0 tok/s. Gains of 4.74%, 3.18% and 3.93% across three runs gave a median of **3.93%**.

[CUDA loader](cuda/pair4.cuh) · [Dispatch and fallback](cuda/dispatch.cuh) · [Matrix tests](data/micro.csv) · [Nsight statistics](data/profiles.json)

A separate three-way experiment varied the set of repacked tensors. Each prompt contained 4K tokens. The single request generated 32 tokens. At concurrency eight, each request generated 128.

| Repacked weights | Extra GPU GiB | Single TTFT (ms) | 8-way rate (tok/s) |
| --- | ---: | ---: | ---: |
| Original library | 0 | 608.1 | 133.04 |
| Gate and up, 34 tensors | 4.52 | 586.4 | 136.11 |
| Add down, 63 tensors | 8.37 | 573.5 | 138.33 |

**Against this experiment’s baseline**, repacking 34 tensors saved 21.8 ms to first text for a single request and increased throughput **2.44%** at concurrency eight. Repacking 63 tensors saved 34.7 ms and increased throughput **3.98%**, at a cost of 8.37 GiB.

Tables show three-run median rates. Gains use the median of changes within each round before rounding. Dividing displayed rates can give a different result.

The [Triton projection plugin](projection/plugin.py) passed screening on 18 of 20 shapes. [Service tests](data/projection_service.csv) showed throughput declines of 0.47% at 4K and 0.45% at 32K with eight concurrent requests. The plugin remains disabled by default.

### Does repacking still help at a larger micro-batch?

**The 3.98% throughput gain for 63 repacked tensors was measured in the three-arm test with micro-batch 1,024 and eight fixed 64K slots.** At the same 4K input, 128 output and concurrency eight, the shared 324K pool with micro-batch 2,048 yielded median rates of 131.6 tok/s for stock and 130.5 for repacking. The repacked median was 0.8% lower and memory use rose 8.4 GiB. The 40K runs used stock kernels.

**The three-run ranges overlap, so the evidence does not establish a consistent slowdown.** Stock ranged from 127.6 to 132.1 tok/s and repacking from 113.0 to 133.8. Both the micro-batch and the context layout changed between experiments, leaving their individual effects unresolved.

### Can a vLLM layer use the GGUF auxiliary tables?

A Qwen4 embedding layer in vLLM ran both table formats. Each token looks up 16 rows of 128 values. The staged path copies compressed rows into an intermediate tensor before unpacking and dequantizing. A fused Triton kernel uses 64-bit offsets to read rows and writes BF16 values directly, removing the intermediate copy.

| Table | Tokens | Staged (µs) | Fused (µs) | Time saved |
| --- | ---: | ---: | ---: | ---: |
| GSQ-RCO IQ3 · Q8_0 | 8 | 4.134 | 1.293 | 68.7% |
| GSQ-RCO IQ3 · Q8_0 | 4096 | 42.784 | 22.336 | 47.8% |
| Unsloth IQ3 · IQ4_NL | 8 | 4.460 | 1.414 | 68.3% |
| Unsloth IQ3 · IQ4_NL | 4096 | 31.610 | 16.614 | 47.4% |

**Fusion cut lookup time by 47.4% to 68.7%.** Both formats matched the independent gguf-py decoder exactly over 9,453,568 BF16 values each.

**Scope**　The two custom paths time lookup and decoding only. They exclude computing IDs, loading weights and running the rest of the model. A full GGUF service still needs expert weight mapping, merged projections, MTP integration and model loading. End-to-end performance on the same GGUF across vLLM and llama.cpp remains unmeasured.

The layer’s share of end-to-end time was not measured. Service throughput gains cannot be inferred from this microbenchmark.

[Triton implementation](lab/packed_ple.py) · [Validation and timing](lab/bench_ple.py) · [Reproduction](lab/README.en.md)

## 4. Request admission under mixed traffic

Only the admission policy changed on the FP8 service. Each four-second replay sent 16 short prompts of 512 tokens and four long prompts of 32K, all with 128 output tokens. Across three runs, 48 short requests had **2 seconds to start and 5 seconds to finish**, including queue time.

| Policy | On time | Short TTFT p95 (s) | Short finish p95 (s) | Long finish p95 (s) | Total tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 0 | 11.30 | 12.99 | 13.21 | 155.3 |
| One long | 11 | 2.79 | 7.06 | 15.11 | 141.4 |
| Short priority | 48 | 0.29 | 2.38 | 17.86 | 139.5 |

**Short-request compliance rose from 22.9% to 100%, a gain of 77.1 percentage points.** Against the one-long-request limit, short priority reduced short p95 completion time by 66.3% (4.68 s) and increased long p95 completion time by 18.2% (2.75 s). Aggregate throughput fell from 141.4 to 139.5 tok/s.

![Time to first text and completion for the same short request under two policies](figures/timeline.en.svg)

**For the same short request, TTFT fell from 1.76 to 0.13 s and completion time from 6.35 to 1.84 s.**

The chart follows short request 14 in run two. [Queue code](serving/admission.py) · [Request records](data/traffic.csv)

On a separate set of 48 holdout questions, adaptive switching delivered 15 more correct answers on time (25 → 40) and one fewer correct answer overall (41 → 40).

<details>
<summary>Shared 324K capacity and actual prompt length</summary>

**This experiment used a separate shared 324K pool** with 331,776 positions across eight slots. A request could exceed the original 64K slot limit. The first two rows cover three runs each. The last row is a single probe. Rates include prefill.

| Input | Output | Concurrency | Median TTFT (s) | Median finish (s) | Total tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 300 | 300 | 8 | 0.54 | 5.98 | 399.2 |
| 512 | 512 | 8 | 0.52 | 9.94 | 413.2 |
| 330,752 | 512 | 1 | 79.79 | 85.31 | 6.0 |

**The 399.2 tok/s result used only 300 input tokens per request.** A single 323K prompt took 79.79 seconds to produce first text. Generation averaged about 93 tok/s after prefill and 6.0 tok/s across the full request.

[Shared capacity measurements](data/capacity.json) · [Changed questions, document edits, and extra turns](data/cache.csv)

</details>

## 5. Choosing a configuration

| Workload | Starting setup | Measured result | Limit |
| --- | --- | --- | --- |
| Background, 8 × 40K in, 300 out | GSQ-RCO IQ3, shared 324K, batch and micro-batch 2,048, MTP off | 37.25 tok/s, median TTFT 29.48 s, median finish 62.85 s | 24 requests per setting. Accuracy at 40K remains untested. |
| Interactive, eight concurrent, 512 in and out | FP8, MTP-3, 4,096 tokens per step | 597.8 tok/s, median TTFT 0.290 s, p95 TTFT 0.504 s | At 32K median TPOT rose 47.3%. |
| Follow-ups on a 323K document | GSQ-RCO IQ3, shared 324K, micro-batch 1,024. Keep the prefix and change only the final question | TTFT fell from 66.65 to 0.46 s | One document. Both modes scored 0/4 on cross-turn totals. |
| 16 short requests mixed with 4 long ones | FP8, budget 4,096, MTP-3, short priority. Defer long arrivals by at most 7 s | 48/48 short requests on time, long p95 finish 17.86 s | Long p95 rose 2.75 s and total throughput fell. |

Each row has its own baseline. **Gains cannot be added.** Short requests must start within 2 s and finish within 5 s. The arrival pattern was synthetic. Replay actual traffic before deployment.

**Comparing FP8 tail latency.** With MTP-3, eight concurrent requests and 512 tokens in and out, lowering the budget from 8,192 to 4,096 cut p95 TTFT from 5.737 to 0.504 s. The 2.749 s value came from the separate MTP test at 300 in, 300 out and budget 8,192. It cannot serve as the baseline for this budget change.

**Limits and negative results**　FP8 lost 3.2% with MTP-3 at 32K. Throughput with the Triton projection plugin was 0.47% lower at 4K and 0.45% lower at 32K. Repacking at micro-batch 2,048 with shared KV had a 0.8% lower median with overlapping three-run ranges. Fused lookup covers one layer. Strict long-text quality used only 12 cases, and the 40K timing run has no corresponding long-text grade. This single-GPU study cannot predict production or multi-GPU performance.

## 6. Verification and reproduction

The following commands recompute metrics and test timing, queue behavior and data consistency using only the Python 3.10+ standard library.

```bash
python -m tools.analyze
python lab/verify_results.py
python -m unittest discover -s tests -v
```

Published timings cover 2,193 fixed-length deployment and CUDA requests, 480 mixed requests, 1,008 [MTP controls](data/controls.json) and 624 [depth and micro-batch requests](lab/evidence.json). See the [reproduction guide](REPRODUCE.en.md) for weights, software and commands.

The model, GSQ-RCO and Unsloth quantization, inference engines and MTP implementation come from upstream projects. This repository implements CUDA weight repacking and dispatch, a fused Triton embedding lookup, a Triton projection plugin, request admission policies, streaming benchmarks and metric verification.
