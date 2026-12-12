# Optimizing Qwen4 on a single NVIDIA L40

[中文](REPORT.md) · **English**　|　[Project overview](README.en.md) · [Reproduction guide](REPRODUCE.en.md) · [English PDF](reports/Qwen4-L40.en.pdf)

**Qwen4-35B-A3B　·　1 × NVIDIA L40　·　December 2026**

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

<details>
<summary>Engine, weight and auxiliary table settings</summary>

All three GGUF setups ran llama.cpp at micro-batch 512 with MTP off. GSQ-RCO IQ3_XXS used a Q8_0 auxiliary table. Unsloth UD-IQ3_XXS and UD-Q4_K_M used their respective IQ4_NL tables. FP8 ran vLLM with a CPU FP8 table, NVFP4 KV, MTP-3, and an 8,192-token budget.

</details>

### How long to first text, and how much GPU memory?

Each request had 512 tokens in and 512 out at concurrency eight. TTFT measures the wait for first text. Finish time covers the full reply. p95 is the 95th percentile of the wait times. GPU memory is the median sampled service usage across three runs, including caches.

| Baseline | GPU memory (GiB) | Median TTFT (s) | p95 TTFT (s) | Median finish (s) |
| --- | ---: | ---: | ---: | ---: |
| GSQ-RCO IQ3 | 22.0 | 0.83 | 1.13 | 9.62 |
| Unsloth IQ3 | 24.3 | 0.80 | 1.03 | 10.02 |
| Unsloth Q4 | 30.1 | 0.79 | 0.99 | 10.83 |
| FP8 | 42.0 | 0.50 | 5.74 | 6.91 |

FP8 had the fastest median start but the longest tail. Its p95 time to first text was **5.74 s** against **1.13 s** for GSQ-RCO IQ3, which also used the least memory. This prompted the separate FP8 budget test.

<details>
<summary>Median first text and completion times at all prompt lengths</summary>

Column headings give the prompt length. Each request generates 512 tokens. Times in seconds, lower is better.

#### Median TTFT, concurrency 1

| Baseline | 512 in | 4K in | 32K in | 60K in |
| --- | ---: | ---: | ---: | ---: |
| GSQ-RCO IQ3 | 0.13 | 0.74 | 6.05 | 11.44 |
| Unsloth IQ3 | 0.12 | 0.69 | 5.78 | 10.90 |
| Unsloth Q4 | 0.12 | 0.65 | 5.45 | 10.28 |
| FP8 | 0.10 | 0.32 | 2.72 | 5.29 |

#### Median finish, concurrency 1

| Baseline | 512 in | 4K in | 32K in | 60K in |
| --- | ---: | ---: | ---: | ---: |
| GSQ-RCO IQ3 | 3.98 | 4.79 | 10.29 | 15.87 |
| Unsloth IQ3 | 4.22 | 4.97 | 10.27 | 15.57 |
| Unsloth Q4 | 4.45 | 5.19 | 10.16 | 15.21 |
| FP8 | 3.18 | 3.53 | 5.97 | 8.60 |

#### Median TTFT, concurrency 8

| Baseline | 512 in | 4K in | 32K in | 60K in |
| --- | ---: | ---: | ---: | ---: |
| GSQ-RCO IQ3 | 0.83 | 2.46 | 26.24 | 48.96 |
| Unsloth IQ3 | 0.80 | 2.32 | 24.92 | 46.45 |
| Unsloth Q4 | 0.79 | 2.23 | 23.71 | 44.24 |
| FP8 | 0.50 | 1.33 | 11.35 | 26.20 |

#### Median finish, concurrency 8

| Baseline | 512 in | 4K in | 32K in | 60K in |
| --- | ---: | ---: | ---: | ---: |
| GSQ-RCO IQ3 | 9.62 | 15.67 | 65.93 | 115.76 |
| Unsloth IQ3 | 10.02 | 15.88 | 63.92 | 111.11 |
| Unsloth Q4 | 10.83 | 16.43 | 62.27 | 107.30 |
| FP8 | 6.91 | 9.17 | 24.97 | 41.88 |

</details>

### Answer quality before tuning

Cells show **correct answers**. Column headings give the number of questions. These sequential tests ran separately from the fixed-length speed tests.

| Baseline | Math (200) | Strict JSON (110) | Long text (12) |
| --- | ---: | ---: | ---: |
| GSQ-RCO IQ3 | 191 | 85 | 12 |
| Unsloth IQ3 | 191 | 80 | 12 |
| Unsloth Q4 | 184 | 84 | 10 |
| FP8 | 190 | 84 | 10 |

I ran 200 GSM8K math questions, 110 structured questions, and 12 long-document chat questions sequentially. There were four long questions each at about 8K, 32K, and 60K tokens. Strict JSON required a natural stop and a direct parse to the expected object.

Both IQ3 deployments answered 191 math questions correctly. GSQ-RCO handled five more strict JSON cases. The tiny long-text sample is sensitive to formatting. All four passed all 12 after stripping Markdown fences.

[Batch records](data/batches.csv) · [Request timings](data/latency.csv) · [Per-item scores](data/quality.csv)

## 2. GSQ-RCO IQ3 before and after tuning

I used the same **GSQ-RCO IQ3_XXS** weights and upstream llama.cpp CUDA library throughout. The original micro-batch was 512 with MTP off. First I raised the micro-batch to 1,024, then enabled upstream MTP-3 speculative decoding while keeping it at 1,024.

The original setting comes first in each table. Higher throughput and lower times are better. TPOT estimates time per output token after the first.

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

**MTP produced most of the single-request gain.** A larger micro-batch alone barely moved throughput. With MTP, first text arrived 8 ms later, but time per subsequent token fell from 7.53 to 4.42 ms. The typical reply finished about 1.6 s earlier.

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

**The larger batch alone raised paired throughput 12.5% and cut median TTFT by 3.84 s.** MTP added about 2 tok/s but made the median start about 1.8 s later than the batch-only result. For time to first text I would choose the middle setting.

**Quality check** &nbsp; Raising the micro-batch alone preserved the exact text of all 310 short answers. Adding MTP changed the math score from 191 to 189 out of 200. Strict JSON stayed at 85 and long text at 12 correct.

<details>
<summary>Rates for these settings at all four prompt lengths</summary>

Each request generated 512 tokens. Columns give actual input length. Values are aggregate tok/s.

### One request at a time, output tokens per second

| GSQ-RCO IQ3 | 512 in | 4K in | 32K in | 60K in |
| --- | ---: | ---: | ---: | ---: |
| Original | 128.4 | 106.9 | 49.7 | 32.2 |
| Larger batch | 128.3 | 109.6 | 54.9 | 36.9 |
| Larger batch with MTP | 218.1 | 163.6 | 61.5 | 38.1 |

### Eight concurrent requests, total output tokens per second

| GSQ-RCO IQ3 | 512 in | 4K in | 32K in | 60K in |
| --- | ---: | ---: | ---: | ---: |
| Original | 424.3 | 257.8 | 61.2 | 34.8 |
| Larger batch | 427.6 | 272.1 | 68.9 | 40.1 |
| Larger batch with MTP | 449.1 | 269.4 | 70.8 | 41.2 |

</details>

## 3. FP8 before and after reducing the scheduling budget

I changed only `max_num_batched_tokens` in vLLM, reducing the per-step token budget from 8,192 to 4,096. FP8 weights, the 64K limit, eight running sequences, MTP-3 and NVFP4 KV cache stayed fixed.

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

**Users with the longest waits benefited most.** Median paired throughput increased 20.3%. Before tuning, two requests per run waited more than two seconds for first text. After tuning none did.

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

**At 32K the GPU delivered slightly more tokens per second, but the typical user waited longer.** Median time per output token grew about 47%. Median completion rose from 24.97 to 27.60 s. I would retain 8,192 for comparison on long streaming tasks.

Both budgets returned identical text on 310 short questions, with 190 correct math answers and 84 correct strict JSON answers. Strict long-text scores were 10 before and 11 after out of 12.

<details>
<summary>Rates for these settings at all four prompt lengths</summary>

Each request generated 512 tokens. Columns give actual input length. Values are aggregate tok/s.

### One request at a time, output tokens per second

| FP8 setting | 512 in | 4K in | 32K in | 60K in |
| --- | ---: | ---: | ---: | ---: |
| Original budget 8,192 | 162.8 | 145.5 | 84.0 | 58.3 |
| Budget 4,096 | 162.9 | 145.3 | 82.4 | 59.9 |

### Eight concurrent requests, total output tokens per second

| FP8 setting | 512 in | 4K in | 32K in | 60K in |
| --- | ---: | ---: | ---: | ---: |
| Original budget 8,192 | 490.1 | 385.3 | 125.1 | 73.0 |
| Budget 4,096 | 597.8 | 420.8 | 129.5 | 79.2 |

</details>

At 512 input tokens, the three throughput gains were 16.9%, 31.3%, and 20.3%. Look for `fp8_base` and `fp8_policy` in the [batch records](data/batches.csv) and [request timings](data/latency.csv).

### An optimization I left off by default

Some projections in the FP8 model still use BF16. I wrote a small-batch Triton kernel that reuses a weight tile across input rows, computes products and reductions in FP32, and writes BF16 outputs. The vLLM plugin checks the exact shape, falls back to the original operation outside the approved set, and registers a custom operation for the CUDA Graph path.

Eighteen of 20 candidate shapes passed screening. In the full model with 512 input tokens, throughput rose by 1.47% at concurrency one and 1.05% at concurrency eight. With eight concurrent 4K and 32K prompts, it fell by 0.47% and 0.45% respectively. Gains this small are difficult to distinguish from run-to-run variation. I kept the plugin optional.

[Projection kernel](projection/skinny.py) · [Plugin](projection/plugin.py) · [Shape tests](data/projection.csv) · [Service comparison](data/projection_service.csv)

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

## 4. What did the CUDA change alone save on GSQ-RCO IQ3?

Both sides used a micro-batch of 1,024 with MTP and prefix caching off. I compared the installed upstream library against my repacked CUDA path. **This has a separate control from section 2. The gains cannot be added.**

### Service test, eight concurrent requests, 4K in and 128 out

| Metric | Original library | 63 tensors repacked |
| --- | ---: | ---: |
| Throughput (tok/s) | 133.4 | 138.0 |
| Median TTFT (s) | 3.16 | 3.00 |
| p95 TTFT (s) | 5.30 | 5.05 |
| Median TPOT (ms) | 29.52 | 29.10 |
| Median finish (s) | 7.56 | 7.31 |
| p95 finish (s) | 7.67 | 7.42 |

With the profiler off, median paired service throughput rose **3.93%**. In a separate Nsight Systems trace, mean time for the target kernel fell **26.8%**. That kernel accounts for only part of the request.

While profiling the GSQ-RCO IQ3 deployment in llama.cpp, I saw repeated `mul_mat_q` calls in the Nsight Systems timeline. The model file was labeled IQ3_XXS, but the hot kernel's template specified quantization type 21. Matching the GGUF tensor metadata to the engine's type definitions identified 66 expert weight tensors that actually used **IQ3_S**. The target path reached 63 of them during warmup.

### Decode static weights once

The original loader looked up codebook entries, restored signs, and applied scales every time it loaded a tile. I tried a different sign expansion and a larger lookup table with the signs folded in. The first approach gave inconsistent gains. The second ran slower in screening. Since the weights remain fixed for the lifetime of this service, I tried preparing them in the order the GPU would read them.

Before scaling, IQ3_S has just 16 possible signed values, the odd integers from −15 to 15. The mapping `q = (v + 15) / 2` assigns each value a unique integer from 0 to 15. For example, −15, −1, 1, and 15 become 0, 7, 8, and 15. The loader recovers the exact original value with `v = 2q − 15`.

I implemented two pieces of CUDA code. On first use, a kernel packs two codes per byte, groups the weights into 128-row tiles, and stores the scale metadata separately. During matrix multiplication, the tile loader uses 128-bit vector loads and expands the signed bytes in parallel in registers. I retained the upstream matrix multiplication, accumulation, and activation quantization. The original weights remain available for token-by-token decoding.

### Follow the change from a matrix to a full request

**Check the numbers.** I read gate and down-projection weights from the actual GGUF and varied expert routing, input length, random seed, and tile width. FP32 results matched byte for byte in all 144 independent comparisons.

**Check what ran in the engine.** I sent eight concurrent requests with 4K input tokens and 128 output tokens each. Nsight recorded 2,016 IQ3_S calls at the same tile width on each path. Mean time per call fell from 338.5 to 247.7 µs, a **26.8% reduction**. That saved about 183 ms of cumulative GPU kernel time across the batch.

![Reduction in time to first text across six workloads, with the range of three paired runs](figures/ttft.en.svg)

<details>
<summary>Six measured workloads and validation details</summary>

Requests per run in table order were 12, 12, 8, 2, 16 and 8.

#### Single request, 32 tokens out

| Input | Original TTFT (ms) | New TTFT (ms) | Original tok/s | New tok/s |
| --- | ---: | ---: | ---: | ---: |
| 256 | 111 | 102 | 92.19 | 94.77 |
| 512 | 133 | 124 | 85.84 | 88.21 |
| 4K | 608 | 574 | 37.22 | 38.72 |
| 32K | 5097 | 4796 | 5.95 | 6.30 |

#### Concurrency eight, 128 tokens out

| Input | Original TTFT (ms) | New TTFT (ms) | Original tok/s | New tok/s |
| --- | ---: | ---: | ---: | ---: |
| 512 | 784 | 742 | 334.34 | 337.10 |
| 4K | 3158 | 3003 | 133.37 | 137.99 |

The microbenchmark uses the layer 0 down projection and layer 7 gate projection. Each token routes to eight of 256 experts. Two routing distributions, two seeds, three lengths, and six tile widths give 144 comparisons. After eight warmup launches, CUDA Events time 11 rounds of 18 calls each. Nsight compares dispatch off and on in the same custom library at tile width 32. The separate service benchmark uses the original installed library as its control.

[Microbenchmark timings](data/micro.csv) · [Nsight statistics](data/profiles.json) · [CUDA loader](cuda/pair4.cuh) · [Dispatch guards](cuda/dispatch.cuh)

</details>

### Is 34 ms worth another 8 GiB?

At 1,024 tokens and a tile width of 32, the gate projection took 30.7% less time in the microbenchmark. The down projection saved just 0.1%. I built a second variant that kept extra copies of only the gate and up projections, then rotated three configurations through three fresh rounds.

In the paired test, a single 4K prompt with 32 output tokens cut median TTFT from 608 to 574 ms. The three-way rotation below had its own baseline. All prompts were 4K with 32 tokens out at concurrency one and 128 at eight.

| Repacked weights | Extra GPU GiB | Single TTFT (ms) | 8-way rate (tok/s) |
| --- | ---: | ---: | ---: |
| Original library | 0 | 608.1 | 133.04 |
| Gate and up, 34 tensors | 4.52 | 586.4 | 136.11 |
| Add down, 63 tensors | 8.37 | 573.5 | 138.33 |

**The last 29 tensors cost another 3.85 GiB and saved about 13 ms.** For a resident model with memory to spare, I would try the 34-tensor variant first. If long contexts need that memory for KV cache, I would keep the original library. There is also an initialization cost. In the two-way experiment, time to first text on the first warmup request rose from 428 to 454 ms.

The implementation assumes immutable weights on one GPU. It falls back to the upstream path when memory headroom is insufficient, a copy is missing during graph capture, or the shape is unsupported. Copies live until process exit. Hot-swapping weights is unsupported.

I checked the CUDA change separately. The original library and both optimized variants produced identical text for 110 structured questions and 12 long-document questions, **including the 25 answers the original got wrong**. With concurrent requests, even repeated runs of the same configuration can differ. Exact matrix outputs are useful numerical evidence, but they cannot guarantee identical concurrent conversations.

<details>
<summary>Concurrent quality tests</summary>

In two runs at concurrency eight, the original CUDA library scored 84 and 83 on the short questions, and the full optimized library scored 84 and 84. On 24 inventory questions with 3,961 input tokens each, the scores were 23 and 23 for the original and 24 and 23 for the full variant. [Per-item scores and output hashes](data/quality.csv)

</details>

## 5. Who finishes sooner when short and long requests mix?

I changed only admission to the FP8 service. Each four-second replay sent 16 short prompts of 512 tokens and four long ones of 32K, with 128 tokens out each. Across three runs, the 48 short requests had **2 seconds to start and 5 seconds to finish**, including queue time.

| Policy | On time | Short TTFT p95 (s) | Short finish p95 (s) | Long finish p95 (s) | Total tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 0 | 11.30 | 12.99 | 13.21 | 155.3 |
| One long | 11 | 2.79 | 7.06 | 15.11 | 141.4 |
| Short priority | 48 | 0.29 | 2.38 | 17.86 | 139.5 |

Against the one-long-request limit, short priority increased on-time replies from 11 to all 48. Short p95 completion improved by **4.68 s** while long p95 grew by **2.75 s**. Direct admission had the highest throughput, but no short reply met both deadlines.

Consider short request 14 in the second run.

The 14th short request arrived 3.5 seconds into a traffic replay. Its 512-token prompt shared a GPU with four 32K-token documents. The first text appeared after 1.76 seconds. The reader then waited another 4.59 seconds for the rest of the answer.

I changed when long prompts could enter the engine. With the same prompt and the same 128-token output budget, **the entire answer arrived in 1.84 seconds**.

![Time to first text and completion for the 14th short request in the second run](figures/timeline.en.svg)

### Change when long prompts enter the engine

Short requests go straight through. For prompts of at least 32K tokens, my queue watches for a burst of short arrivals. It gives active short replies time to finish and waits for 0.4 seconds without a new short arrival before releasing long work. A seven-second age limit prevents the policy from deferring a long request indefinitely. The engine can still queue it after release.

### How many correct answers arrived on time?

I switched to questions with reference answers and allowed natural stops. Each set has 48 questions. I counted both on-time correct answers and all correct answers.

| Set | Policy | Correct on time | All correct | Long p95 (s) |
| --- | ---: | ---: | ---: | ---: |
| Chat | One long at a time | 21 | 34 | 8.73 |
| Chat | Short priority | 35 | 35 | 14.58 |
| Holdout | One long at a time | 25 | 41 | 8.91 |
| Holdout | Adaptive | 40 | 40 | 14.17 |

I also implemented a policy that uses the gap between recent short arrivals to decide when to give short requests priority. The aim was to let documents through sooner during quiet periods. On a separate set of 48 short questions, the number of correct answers delivered on time rose from 25 to 40 compared with the corresponding FIFO baseline. Without the deadline, the number correct went from 41 to 40. Long-request p95 completion rose from 8.91 to 14.17 seconds. The main gain was **when correct answers arrived**.

<details>
<summary>Check the example above, run order, and queue implementations</summary>

The chart uses `scenario=fixed`, `run=2`, `id=13` in the [request records](data/traffic.csv). IDs start at zero. I picked this request to illustrate a reply that met the first-text target but missed the completion deadline. The second segment covers the entire period from first text to completion, including ongoing generation. The aggregate results include every short request.

The three policies rotated through the same warm service over three runs. Each run contained only 16 short and four long requests. With nearest-rank percentiles, each group's p95 is its maximum for that run. The table reports the median of those three values. Fixed-length generation and natural chat use different inputs and have separate controls.

[FIFO limiter](serving/fifo.py) · [Short-request priority](serving/admission.py) · [Adaptive policy](serving/switching.py) · [Replay client](tools/replay.py)

</details>

## 6. What does a 324K context mean for speed?

I configured a 324K context pool shared by eight GSQ-RCO IQ3 slots. The short workloads each ran three times. The last row is one document that filled most of the pool. Throughput includes the time spent processing the prompt.

| Input | Output | Concurrency | Median TTFT (s) | Median finish (s) | Total tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 300 | 300 | 8 | 0.54 | 5.98 | 399.2 |
| 512 | 512 | 8 | 0.52 | 9.94 | 413.2 |
| 330,752 | 512 | 1 | 79.79 | 85.31 | 6.0 |

**The 399.2 tok/s result used just 300 input tokens per request.** With an actual 323K prompt, generation after prefill still ran at about 93 tok/s, but the user waited nearly 80 seconds for the first text. Including prefill brought the average down to 6.0 tok/s.

### How much can a cached follow-up save?

The separate chat test below compares full recomputation with prefix reuse.

| Same 323K document | Tokens reused | Recomputed | Full TTFT (s) | Cached TTFT (s) |
| --- | ---: | ---: | ---: | ---: |
| Change last question | 329,782 | 1,029 | 66.65 | 0.46 |
| Append one turn | 330,819 | 36 | 66.80 | 0.20 |
| Edit the start | 0 | 330,810 | 66.83 | 66.39 |

Follow-up questions have different economics. In a separate chat experiment, I kept the document fixed and changed only the final question. The server reused 329,782 tokens and processed just 1,029 again. Time to first text fell from 66.65 to 0.46 seconds. Editing the beginning of the document dropped reuse to zero and pushed the wait back to about 66 seconds. Three 60K documents showed a similar pattern, with median time to first text falling from 9.54 to 0.27 seconds.

On a harder task that required combining values across turns, cached and fully recomputed requests both scored 0/4. Reusing a prefix saved the cost of reading it again. Reasoning across turns still needs a separate test.

[Shared capacity measurements](data/capacity.json) · [Changed questions, document edits, and extra turns](data/cache.csv)

### Choosing a configuration

- **Interactive questions alongside background documents.** Record arrival, first text, and completion for each request. Test admission policies first, then check whether document users can tolerate the added delay.
- **More throughput from one GPU.** Test the engine budget or micro-batch at actual prompt lengths. The FP8 short-prompt result and the IQ3 long-document gain have different baselines. Their percentages cannot be combined.
- **Lower time to first text.** Profile the target workload in Nsight. For a resident GSQ-RCO IQ3 service with memory to spare, start with the 34-tensor variant. For repeated queries on the same document, test prefix reuse first.

### Environment and verification

I ran Qwen4-35B-A3B on a single NVIDIA L40. The model, quantization, core engines, Flash Attention, and MTP are upstream work. I implemented the CUDA repacking and dispatch, Triton projection and plugin, admission policies, controlled comparisons, streaming client, and analysis. The tests cover one GPU and controlled replays. Multi-GPU communication and production traffic remain untested.

<details>
<summary>Hardware, software, sample counts, timing, and statistics</summary>

- **Hardware.** SM89, 46,068 MiB visible GPU memory, 300 W power limit, unlocked clocks. EPYC 9K84 with 48 logical CPUs and about 185 GiB RAM visible to the VM.
- **Software.** llama.cpp b13084, vLLM 0.35.0rc1.dev707, PyTorch 2.14.0, Triton 3.8.0, NVCC 13.0.88, driver 580.126.20.
- **Workloads.** 1K means 1,024 tokens. Standard request limit 64K. Deployment and auxiliary-table comparisons included 1,593 requests. The two CUDA experiments included 348 and 252. Mixed traffic added 480. Fixed-length tests used pretokenized synthetic prompts, temperature zero, and no cross-request prefix reuse. Warm local HTTP timings exclude model loading, tokenization, and public network latency.
- **Timing.** TTFT starts at submission and ends at the first nonempty text chunk. TPOT estimates the interval between output tokens by dividing the time from first to last text by output tokens minus one. A chunk can contain multiple tokens. E2E runs from submission through response completion. Aggregate throughput divides total output tokens by batch wall time, including prefill, queuing, generation, and drain.
- **Statistics.** Rates are medians of three runs. Percentages are medians of paired changes, which can differ from dividing two displayed medians. Deployment latency percentiles pool requests across runs. CUDA and mixed-traffic results use the median of the three per-run percentiles. With nearest-rank percentiles and at most 16 observations, p95 is the maximum of that run.

</details>

Run `python -m tools.analyze` at the repository root to recompute the main results from the published data without a GPU. The [reproduction guide](REPRODUCE.en.md) covers commands, inputs, and the limits of independent verification.
