# Qwen4 inference on a single NVIDIA L40

[中文](README.md) · **English**　|　[**English PDF**](reports/Qwen4-L40.en.pdf) · [Full report](REPORT.en.md) · [Reproduction guide](REPRODUCE.en.md) · [Data](data/)

This benchmark compares four quantized deployments of **Qwen4-35B-A3B on one NVIDIA L40 (46,068 MiB)**. After establishing the baseline for each deployment, controlled tests measure the effects of engine settings, CUDA weight loading and request admission with weights and workloads held fixed.

## 1. Baseline performance across four quantized deployments

The tables report output throughput at concurrency eight and one. Each request generates 512 tokens. Columns indicate the actual prompt length, with 1K equal to 1,024 tokens. Throughput divides total output tokens by batch wall time, including prompt processing.

### Aggregate throughput at concurrency eight (tok/s)

| Baseline | 512 in | 4K in | 32K in | 60K in |
| --- | ---: | ---: | ---: | ---: |
| GSQ-RCO IQ3 | 424.3 | 257.8 | 61.2 | 34.8 |
| Unsloth IQ3 | 409.5 | 258.0 | 63.3 | 36.1 |
| Unsloth Q4 | 376.4 | 246.2 | 64.8 | 37.3 |
| FP8 | 490.1 | 385.3 | 125.1 | 73.0 |

**Baseline comparison** &nbsp; FP8 led at all four lengths. At 512 tokens, GSQ-RCO IQ3 delivered 12.7% more throughput than Unsloth Q4. At 60K, Unsloth Q4 led GSQ-RCO IQ3 by 7.4%. These gaps reflect different deployments.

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

| Baseline | Math (200) | Strict JSON (110) | Long text (12) |
| --- | ---: | ---: | ---: |
| GSQ-RCO IQ3 | 191 | 85 | 12 |
| Unsloth IQ3 | 191 | 80 | 12 |
| Unsloth Q4 | 184 | 84 | 10 |
| FP8 | 190 | 84 | 10 |

Both IQ3 deployments answered 191 math questions correctly. GSQ-RCO IQ3 passed five more strict JSON cases than Unsloth IQ3. All four passed the 12 long-document questions after removing Markdown fences. This sample is too small to establish a general quality ranking.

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

## 2. Before and after tuning with the same weights and workload

The table uses concurrency eight and 512 output tokens per request. Both GSQ-RCO IQ3 rows use the same baseline of micro-batch 512 with MTP off. The FP8 baseline schedules up to 8,192 tokens per step.

Throughput values are medians over three runs. Percentage changes are calculated within each paired run and then summarized by their median. For FP8 at 512 input tokens the three gains were 16.9%, 31.3% and 20.3%, giving **20.3%**. Dividing two throughput medians can yield a different figure.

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
| Median finish (s) | 3.98 | 3.99 | 2.40 |
| p95 finish (s) | 4.01 | 4.05 | 2.79 |
| GPU memory (GiB) | 22.0 | 22.8 | 25.6 |

**Throughput rose 69.9% and median completion time fell 39.8% versus the baseline.** The larger micro-batch alone changed throughput by -0.1%. Upstream MTP-3 accounted for most of the gain. Median TTFT increased by about 8 ms and GPU memory by 3.6 GiB.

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

## 3. CUDA weight loading for GSQ-RCO IQ3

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

The [Triton projection plugin](projection/plugin.py) passed screening on 18 of 20 shapes. [Service tests](data/projection_service.csv) showed throughput declines of 0.47% at 4K and 0.45% at 32K with eight concurrent requests. The plugin remains disabled by default.

## 4. Request admission under mixed traffic

Only the admission policy changed on the FP8 service. Each four-second replay sent 16 short prompts of 512 tokens and four long prompts of 32K, all with 128 output tokens. Across three runs, 48 short requests had **2 seconds to start and 5 seconds to finish**, including queue time.

| Policy | On time | Short TTFT p95 (s) | Short finish p95 (s) | Long finish p95 (s) | Total tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 0 | 11.30 | 12.99 | 13.21 | 155.3 |
| One long | 11 | 2.79 | 7.06 | 15.11 | 141.4 |
| Short priority | 48 | 0.29 | 2.38 | 17.86 | 139.5 |

**Short-request compliance rose from 22.9% to 100%, a gain of 77.1 percentage points.** Against the one-long-request limit, short priority reduced short p95 completion time by 66.3% (4.68 s) and increased long p95 completion time by 18.2% (2.75 s). Aggregate throughput fell from 141.4 to 139.5 tok/s.

![Time to first text and completion for the same short request under two policies](figures/timeline.en.svg)

The chart follows short request 14 in run two. [Queue code](serving/admission.py) · [Request records](data/traffic.csv)

<details>
<summary>Shared 324K capacity and actual prompt length</summary>

Eight GSQ-RCO IQ3 slots shared a 324K context pool. The first two workloads each ran three times. The last row is one long-prompt probe. Throughput includes prompt processing.

| Input | Output | Concurrency | Median TTFT (s) | Median finish (s) | Total tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 300 | 300 | 8 | 0.54 | 5.98 | 399.2 |
| 512 | 512 | 8 | 0.52 | 9.94 | 413.2 |
| 330,752 | 512 | 1 | 79.79 | 85.31 | 6.0 |

**The 399.2 tok/s result used only 300 input tokens per request.** A single 323K prompt took 79.79 seconds to produce first text. Generation averaged about 93 tok/s after prefill and 6.0 tok/s across the full request.

[Shared capacity measurements](data/capacity.json) · [Changed questions, document edits, and extra turns](data/cache.csv)

</details>

## 5. Verification and reproduction

The following commands recompute metrics and test timing, queue behavior and data consistency using only the Python 3.10+ standard library.

```bash
python -m tools.analyze
python -m unittest discover -s tests -v
```

The repository includes 2,193 fixed-workload request timings, 480 mixed-traffic records, per-item scores, Nsight kernel statistics, and synthetic token inputs for replay. For a GPU run, supply the weights and matching engine builds described in the [reproduction guide](REPRODUCE.en.md).

The model, GSQ-RCO and Unsloth quantization, inference engines and MTP implementation come from upstream projects. This repository implements CUDA weight repacking and dispatch, a Triton projection plugin, request admission policies, streaming benchmarks and metric verification.
