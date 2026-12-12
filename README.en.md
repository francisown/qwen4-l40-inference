# Qwen4 inference on a single NVIDIA L40

[中文](README.md) · **English**　|　[**English PDF**](reports/Qwen4-L40.en.pdf) · [Full report](REPORT.en.md) · [Reproduction guide](REPRODUCE.en.md) · [Data](data/)

I tested four quantized deployments of **Qwen4-35B-A3B on one NVIDIA L40 (46,068 MiB)**. I ran identical requests on the four starting configurations, then kept the weights fixed to tune GSQ-RCO IQ3 and FP8 separately.

## 1. Which of the four starting configurations was fastest?

Each row is a deployment. Each column gives the **actual prompt length per request**. Every request generates 512 tokens. 1K means 1,024 tokens. The values count output tokens per second across the GPU, including prompt processing time. **Higher is faster.**

### Eight concurrent requests, total output tokens per second

| Baseline | 512 in | 4K in | 32K in | 60K in |
| --- | ---: | ---: | ---: | ---: |
| GSQ-RCO IQ3 | 424.3 | 257.8 | 61.2 | 34.8 |
| Unsloth IQ3 | 409.5 | 258.0 | 63.3 | 36.1 |
| Unsloth Q4 | 376.4 | 246.2 | 64.8 | 37.3 |
| FP8 | 490.1 | 385.3 | 125.1 | 73.0 |

**FP8 led at all four lengths.** Among the three GGUF setups, GSQ-RCO IQ3 led at 512 tokens, while Unsloth Q4 led at 32K and 60K. At 32K and concurrency eight, GSQ-RCO IQ3 delivered 61.2 tok/s and Unsloth Q4 delivered 64.8.

### One request at a time, output tokens per second

| Baseline | 512 in | 4K in | 32K in | 60K in |
| --- | ---: | ---: | ---: | ---: |
| GSQ-RCO IQ3 | 128.4 | 106.9 | 49.7 | 32.2 |
| Unsloth IQ3 | 121.6 | 103.0 | 49.8 | 32.9 |
| Unsloth Q4 | 114.9 | 98.6 | 50.4 | 33.7 |
| FP8 | 162.8 | 145.5 | 84.0 | 58.3 |

“Original” means the starting setup for each deployment. The three GGUFs used llama.cpp with MTP off. FP8 started with vLLM and MTP-3 enabled. Engine and cache differences also affect the ranking. NVFP4 was the KV cache format for FP8. There was no separate FP4 weight or full BF16 run.

### Answer quality before tuning

Cells show **correct answers**. Column headings give the number of questions. These sequential tests ran separately from the fixed-length speed tests.

| Baseline | Math (200) | Strict JSON (110) | Long text (12) |
| --- | ---: | ---: | ---: |
| GSQ-RCO IQ3 | 191 | 85 | 12 |
| Unsloth IQ3 | 191 | 80 | 12 |
| Unsloth Q4 | 184 | 84 | 10 |
| FP8 | 190 | 84 | 10 |

Both IQ3 deployments answered 191 math questions correctly. GSQ-RCO handled five more strict JSON cases. The tiny long-text sample is sensitive to formatting. All four passed all 12 after stripping Markdown fences.

<details>
<summary>How long to first text, and how much GPU memory?</summary>

Each request had 512 tokens in and 512 out at concurrency eight. TTFT measures the wait for first text. Finish time covers the full reply. p95 is the 95th percentile of the wait times. GPU memory is the median sampled service usage across three runs, including caches.

| Baseline | GPU memory (GiB) | Median TTFT (s) | p95 TTFT (s) | Median finish (s) |
| --- | ---: | ---: | ---: | ---: |
| GSQ-RCO IQ3 | 22.0 | 0.83 | 1.13 | 9.62 |
| Unsloth IQ3 | 24.3 | 0.80 | 1.03 | 10.02 |
| Unsloth Q4 | 30.1 | 0.79 | 0.99 | 10.83 |
| FP8 | 42.0 | 0.50 | 5.74 | 6.91 |

FP8 had the fastest median start but the longest tail. Its p95 time to first text was **5.74 s** against **1.13 s** for GSQ-RCO IQ3, which also used the least memory. This prompted the separate FP8 budget test.

</details>

[Batch records](data/batches.csv) · [Request timings](data/latency.csv) · [Per-item scores](data/quality.csv)

## 2. Before and after on the same weights

### GSQ-RCO IQ3, separating micro-batching and MTP

I used the same **GSQ-RCO IQ3_XXS** weights and upstream llama.cpp CUDA library throughout. The original micro-batch was 512 with MTP off. First I raised the micro-batch to 1,024, then enabled upstream MTP-3 speculative decoding while keeping it at 1,024.

Each request produces 512 tokens at **concurrency eight**. Each column compares aggregate tok/s at the same prompt length.

| GSQ-RCO IQ3 | 512 in | 4K in | 32K in | 60K in |
| --- | ---: | ---: | ---: | ---: |
| Original | 424.3 | 257.8 | 61.2 | 34.8 |
| Larger batch | 427.6 | 272.1 | 68.9 | 40.1 |
| Larger batch with MTP | 449.1 | 269.4 | 70.8 | 41.2 |

At 32K, the larger batch cut median TTFT from 26.24 to 22.40 s. Adding MTP raised throughput slightly but brought TTFT back to 24.21 s. **At concurrency one**, MTP mattered more. For 512 input tokens, throughput rose from the original 128.4 to 218.1 tok/s, while correct math answers fell from 191 to 189.

<details>
<summary>Single-request latency, rate and memory</summary>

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

</details>

### FP8, changing only the vLLM step budget

I changed only `max_num_batched_tokens` in vLLM, reducing the per-step token budget from 8,192 to 4,096. FP8 weights, the 64K limit, eight running sequences, MTP-3 and NVFP4 KV cache stayed fixed.

Each request produces 512 tokens at **concurrency eight**. Each column compares aggregate tok/s at the same prompt length.

| FP8 setting | 512 in | 4K in | 32K in | 60K in |
| --- | ---: | ---: | ---: | ---: |
| Original budget 8,192 | 490.1 | 385.3 | 125.1 | 73.0 |
| Budget 4,096 | 597.8 | 420.8 | 129.5 | 79.2 |

Again, concurrency eight with 512 tokens out. At 512 input tokens, p95 TTFT fell from 5.74 to 0.50 s and median paired throughput rose **20.3%**. At 32K, median time per subsequent token increased about 47%.

<details>
<summary>FP8 first text, streaming and completion times</summary>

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

</details>

<details>
<summary>Does changing only the auxiliary table help Unsloth IQ3 or Q4?</summary>

Within each row, I kept the weights fixed and changed only the auxiliary table. Every request generated 512 tokens at micro-batch 512. Both rate columns are in tok/s.

| Deployment | Input | Concurrency | Original IQ4_NL | With Q8_0 |
| --- | ---: | ---: | ---: | ---: |
| Unsloth IQ3 | 512 | 1 | 121.57 | 121.49 |
| Unsloth IQ3 | 4K | 8 | 258.04 | 256.86 |
| Unsloth Q4 | 512 | 1 | 114.93 | 114.63 |
| Unsloth Q4 | 4K | 8 | 246.17 | 245.45 |

All four throughput medians fell by less than 0.5%. I kept the original tables because the swap showed no consistent gain. These runs did not include a separate quality test.

</details>

## 3. My CUDA weight loader

Both sides used a micro-batch of 1,024 with MTP and prefix caching off. I compared the installed upstream library against my repacked CUDA path. **This has a separate control from the settings above. The gains cannot be added.**

The `IQ3_XXS` file contained 66 expert tensors stored as `IQ3_S`. I encoded the 16 possible signed values before scaling in four bits and used 128-bit loads during matrix multiplication. FP32 outputs matched byte for byte in 144 matrix comparisons. With 4K input, 128 output, and concurrency eight, Nsight Systems captured 2,016 matched calls on each side. Mean kernel time fell from **338.5 to 247.7 µs**, a **26.8% reduction**. With profiling off, service throughput rose from **133.4 to 138.0 tok/s**, a median paired gain of **3.93%**.

[CUDA loader](cuda/pair4.cuh) · [Dispatch and fallback](cuda/dispatch.cuh) · [Matrix tests](data/micro.csv) · [Nsight statistics](data/profiles.json)

The independent three-way test used 4K inputs. Single requests generated 32 tokens and concurrent requests generated 128 each.

| Repacked weights | Extra GPU GiB | Single TTFT (ms) | 8-way rate (tok/s) |
| --- | ---: | ---: | ---: |
| Original library | 0 | 608.1 | 133.04 |
| Gate and up, 34 tensors | 4.52 | 586.4 | 136.11 |
| Add down, 63 tensors | 8.37 | 573.5 | 138.33 |

My [Triton projection plugin](projection/plugin.py) passed screening on 18 of 20 shapes, but throughput dipped at both 4K and 32K with eight concurrent requests in vLLM. I kept the [service results](data/projection_service.csv) and left the plugin off by default.

## 4. Request admission in mixed traffic

I changed only admission to the FP8 service. Each four-second replay sent 16 short prompts of 512 tokens and four long ones of 32K, with 128 tokens out each. Across three runs, the 48 short requests had **2 seconds to start and 5 seconds to finish**, including queue time.

| Policy | On time | Short TTFT p95 (s) | Short finish p95 (s) | Long finish p95 (s) | Total tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 0 | 11.30 | 12.99 | 13.21 | 155.3 |
| One long | 11 | 2.79 | 7.06 | 15.11 | 141.4 |
| Short priority | 48 | 0.29 | 2.38 | 17.86 | 139.5 |

Against the one-long-request limit, short priority increased on-time replies from 11 to all 48. Short p95 completion improved by **4.68 s** while long p95 grew by **2.75 s**. Direct admission had the highest throughput, but no short reply met both deadlines.

![Time to first text and completion for the same short request under two policies](figures/timeline.en.svg)

The chart follows short request 14 in run two. [Queue code](serving/admission.py) · [Request records](data/traffic.csv)

<details>
<summary>How much of the shared 324K context was used?</summary>

I configured a 324K context pool shared by eight GSQ-RCO IQ3 slots. The short workloads each ran three times. The last row is one document that filled most of the pool. Throughput includes the time spent processing the prompt.

| Input | Output | Concurrency | Median TTFT (s) | Median finish (s) | Total tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 300 | 300 | 8 | 0.54 | 5.98 | 399.2 |
| 512 | 512 | 8 | 0.52 | 9.94 | 413.2 |
| 330,752 | 512 | 1 | 79.79 | 85.31 | 6.0 |

**The 399.2 tok/s result used just 300 input tokens per request.** With an actual 323K prompt, generation after prefill still ran at about 93 tok/s, but the user waited nearly 80 seconds for the first text. Including prefill brought the average down to 6.0 tok/s.

[Shared capacity measurements](data/capacity.json) · [Changed questions, document edits, and extra turns](data/cache.csv)

</details>

## Check the numbers locally

Python 3.10+ and the standard library are enough to recompute the metrics and run the timing, queue, and data checks.

```bash
python -m tools.analyze
python -m unittest discover -s tests -v
```

The repository includes 2,193 fixed-workload request timings, 480 mixed-traffic records, per-item scores, Nsight kernel statistics, and synthetic token inputs for replay. For a GPU run, supply the weights and matching engine builds described in the [reproduction guide](REPRODUCE.en.md).

The model, GSQ-RCO and Unsloth quantization, engine implementations, and MTP come from upstream projects. My changes cover weight loading, the projection plugin, request admission, and measurement.
