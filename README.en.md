# Qwen4 inference on a single NVIDIA L40

[中文](README.md) · **English**　|　[**English PDF**](reports/Qwen4-L40.en.pdf) · [Full report](REPORT.en.md) · [Reproduction guide](REPRODUCE.en.md) · [Data](data/)

Where does the time go while a user waits for an answer? I ran Qwen4-35B-A3B on one L40 and tested three changes independently. I rewrote a CUDA weight loader in llama.cpp, tuned the token budget in vLLM, and built a queue that controls when long prompts enter the engine.

## What changed on the same GPU?

**Qwen4-35B-A3B · NVIDIA L40 (46,068 MiB) · llama.cpp b13084 / vLLM 0.35.0rc1.dev707**

Each row compares a baseline with a change on identical weights, prompt length, output length, and concurrency. 1K = 1,024 tokens. Throughput counts output tokens per second of batch time, including prefill. Higher is better. Lower time to first text (TTFT) and time per subsequent output token (TPOT) are better. p50 is the median and p95 describes the slower end of the sample.

| Change | In / out / concurrency | Total tok/s | TTFT p50 ms | TTFT p95 ms | TPOT p50 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP8 budget | 512 / 512 / 8 | 490.1 → 597.8 | 496 → 290 | 5737 → 504 | 12.60 → 12.26 |
| FP8 budget | 32K / 512 / 8 | 125.1 → 129.5 | 11352 → 11813 | 27677 → 27548 | 17.49 → 25.77 |
| IQ3 batch | 32K / 512 / 8 | 61.2 → 68.9 | 26241 → 22403 | 51978 → 44484 | 65.67 → 60.36 |
| IQ3 batch + MTP | 512 / 512 / 1 | 128.4 → 218.1 | 130 → 138 | 136 → 144 | 7.53 → 4.42 |
| IQ3 CUDA | 4K / 32 / 1 | 37.2 → 38.7 | 608 → 574 | 612 → 579 | 8.09 → 8.06 |
| IQ3 CUDA | 4K / 128 / 8 | 133.4 → 138.0 | 3158 → 3003 | 5301 → 5047 | 29.52 → 29.10 |

- **FP8 scheduling.** I cut the vLLM budget from 8,192 to 4,096 tokens per step. With 512 input tokens, paired throughput rose **20.3%** and p95 completion fell from 11.89 to 7.99 s. At 32K, TPOT rose about 47%.
- **GSQ-RCO IQ3 settings.** Raising the llama.cpp micro-batch from 512 to 1,024 improved 32K throughput by **12.5%**. Adding MTP-3 brought the single-request rate at 512 input tokens to 218.1 tok/s, but the math score fell from 191/200 to 189/200.
- **GSQ-RCO IQ3 kernel.** I held the micro-batch at 1,024 with MTP off and moved repeated decoding of 63 expert tensors to first use. A single 4K prompt produced text **34 ms earlier** at a cost of 8.37 GiB of additional GPU memory.

Rates are medians of three runs. Gains are medians of paired changes. The comparisons have separate controls, so gains cannot be added. [Batch timings](data/batches.csv) · [Request latencies](data/latency.csv)

## How one reply finished four seconds earlier

During a mixed workload, one short request produced its first text in 1.76 seconds but took 6.35 seconds to finish. When the queue gave active short requests time to finish before admitting more long prompts, the **entire reply arrived in 1.84 seconds**.

![Time to first text and completion for the same short request under two policies](figures/timeline.en.svg)

The chart follows short request 14 in run two. The table covers all three runs. In four seconds, 16 short prompts (512 tokens) and four long prompts (32K) arrived, each requesting 128 output tokens. The short-request target was **first text within 2 s and completion within 5 s**, including queue time.

| Admission | On time | Short TTFT p95 (s) | Short E2E p95 (s) | Long E2E p95 (s) | Total tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 0/48 | 11.30 | 12.99 | 13.21 | 155.3 |
| One long at a time | 11/48 | 2.79 | 7.06 | 15.11 | 141.4 |
| Short priority | **48/48** | **0.29** | **2.38** | 17.86 | 139.5 |

Compared with allowing one long request at a time, short p95 completion improved by **4.68 s** while long p95 completion grew by **2.75 s**. With 16 short and four long requests per run, each p95 is the median of three group maxima. In a separate chat test with natural stops, correct short answers delivered on time rose from 21/48 to 35/48. [Admission code](serving/admission.py) · [All requests](data/traffic.csv)

## Four deployments before tuning

The four speed columns show aggregate tok/s at concurrency eight and 512 output tokens per request, grouped by actual prompt length. The last two columns come from a separate sequential quality test.

| Baseline | 512 | 4K | 32K | 60K | Math / 200 | Strict JSON / 110 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GSQ-RCO IQ3 | 424.3 | 257.8 | 61.2 | 34.8 | 191 | 85 |
| Unsloth IQ3 | 409.5 | 258.0 | 63.3 | 36.1 | 191 | 80 |
| Unsloth Q4 | 376.4 | 246.2 | 64.8 | 37.3 | 184 | 84 |
| FP8 | 490.1 | 385.3 | 125.1 | 73.0 | 190 | 84 |

GSQ-RCO IQ3 led Unsloth Q4 at 512 tokens. The order reversed at 60K. The GGUF deployments used llama.cpp while FP8 ran vLLM with MTP-3. Auxiliary tables and caches also differed. **NVFP4 refers to the KV cache in the FP8 deployment.** There was no separate FP4 weight benchmark. [Per-item scores](data/quality.csv)

<details>
<summary>How much of the shared 324K context did each request use?</summary>

Eight slots shared the 324K pool on GSQ-RCO IQ3. The first two rows each cover three runs. The final row is a single long-prompt probe.

| Input per request | Output | Concurrency | TTFT p50 | E2E p50 | Total throughput |
| --- | ---: | ---: | ---: | ---: | ---: |
| 300 | 300 | 8 | 0.54 s | 5.98 s | 399.2 tok/s |
| 512 | 512 | 8 | 0.52 s | 9.94 s | 413.2 tok/s |
| 330,752 | 512 | 1 | 79.79 s | 85.31 s | 6.0 tok/s |

In a separate chat test, changing only the final question reduced TTFT from 66.65 to 0.46 s. Editing the beginning eliminated prefix reuse. [Capacity](data/capacity.json) · [Cache tests](data/cache.csv)

</details>

## From a kernel trace to a service measurement

The `IQ3_XXS` file contained 66 expert tensors stored as `IQ3_S`. I encoded the 16 possible signed values before scaling in four bits and used 128-bit loads during matrix multiplication. FP32 outputs matched byte for byte in 144 matrix comparisons. With 4K input, 128 output, and concurrency eight, Nsight Systems captured 2,016 matched calls on each side. Mean kernel time fell from **338.5 to 247.7 µs**, a **26.8% reduction**. With profiling off, service throughput rose from **133.4 to 138.0 tok/s**, a median paired gain of **3.93%**.

[CUDA loader](cuda/pair4.cuh) · [Dispatch and fallback](cuda/dispatch.cuh) · [Matrix tests](data/micro.csv) · [Nsight statistics](data/profiles.json)

My [Triton projection plugin](projection/plugin.py) passed screening on 18 of 20 shapes, but throughput dipped at both 4K and 32K with eight concurrent requests in vLLM. I kept the [service results](data/projection_service.csv) and left the plugin off by default.

## Check the numbers locally

Python 3.10+ and the standard library are enough to recompute the metrics and run the timing, queue, and data checks.

```bash
python -m tools.analyze
python -m unittest discover -s tests -v
```

The repository includes 2,193 fixed-workload request timings, 480 mixed-traffic records, per-item scores, Nsight kernel statistics, and synthetic token inputs for replay. For a GPU run, supply the weights and matching engine builds described in the [reproduction guide](REPRODUCE.en.md).

The model, GSQ-RCO and Unsloth quantization, engine implementations, and MTP come from upstream projects. My changes cover weight loading, the projection plugin, request admission, and measurement.
