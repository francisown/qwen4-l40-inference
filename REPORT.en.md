# Qwen4 on one L40 · Measurements and methods

[中文](REPORT.md) · **English**　|　[Project overview](README.en.md) · [Reproduction guide](REPRODUCE.en.md) · [English PDF](reports/Qwen4-L40%20Benchmarks%20and%20Optimization.pdf)

**Qwen4-35B-A3B　·　1 × NVIDIA L40　·　December 2026**

These tables group the measurements by experiment. The PDF follows the deployment, operator and serving decisions. Both use the same measurements.

[1. Baseline measurements across four deployments](#baselines) · [2. GSQ-RCO IQ3 microbatch size and prediction depth](#iq3-tuning) · [3. FP8 step budget and tail latency](#fp8-tuning) · [4. CUDA repacking and fused Triton lookup](#operators) · [5. Admission policies and scored mixed traffic](#admission) · [6. Shared context capacity and prefix reuse](#capacity)

**Reading the tables.** TTFT runs from submission to first nonempty text. The median is p50. Nearest-rank p95 uses position 46 of 48 pooled FP8 short requests. CUDA and mixed traffic use within-run percentiles. Strict JSON requires natural termination and direct parsing to the expected object.

**Evidence.** The repository includes client timings, scores, batch rates and Nsight summaries. Queue times, engine snapshots and available KV memory below are aggregates from archived server counters and logs. Offline checks use the public data only.

**Reference commits**　[Qwen `96ea0a8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/commit/96ea0a8503cae69ab63ba4710bce595e50d2998e) · [ISTA-DASLab `5ad37d0`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/commit/5ad37d0645bfce69cab202c1077fad1243e25bed) · [Unsloth `3260a77`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/commit/3260a77d6f04ad2a5b227b1915b6a1d148140fad). All 39 measured weight files match the public SHA-256 values. See the [reproduction guide](REPRODUCE.en.md) and [file manifest](data/model_manifest.json).

<a id="baselines"></a>

## 1. Baseline measurements across four deployments

**Setup**　Qwen4-35B-A3B on one L40. Baseline GGUF deployments used llama.cpp b13084 with Q8_0 KV and a 512K pool split into eight fixed 64K slots. FP8 used vLLM 0.35.0rc1.dev707 with NVFP4 KV, a 64K limit per request and up to eight sequences. Capacity, draft-depth and 300-token GGUF tests used a separate **shared 324K pool**. 1K = 1,024 tokens.

llama.cpp directly loads the three GGUF variants and dispatches kernels by weight format. vLLM loads the official FP8 Safetensors shards and runs FP8 expert operations. Cross-deployment results include differences in weights, engines and caches. Each intervention uses its own matched baseline.

**Reading the tables**　Concurrency eight means up to eight requests in flight. Each completion frees a slot for the next request until the run is fully dispatched. Each baseline used three fresh launches with 512 output tokens per request. At 512, 4K, 32K and 60K input, each eight-way run used 16, 16, 8 and 8 requests. Serial runs used 8, 6, 4 and 3.

Each row is a deployment. Each column gives the **actual prompt length per request**. Every request generates 512 tokens. 1K means 1,024 tokens. The values count output tokens per second across the GPU, including prompt processing time. **Higher is faster.**

### Eight concurrent requests, total output tokens per second

| Baseline | 512 in | 4K in | 32K in | 60K in |
| --- | ---: | ---: | ---: | ---: |
| GSQ-RCO IQ3 | 424.3 | 257.8 | 61.2 | 34.8 |
| Unsloth IQ3 | 409.5 | 258.0 | 63.3 | 36.1 |
| Unsloth Q4 | 376.4 | 246.2 | 64.8 | 37.3 |
| FP8 | 490.1 | 385.3 | 125.1 | 73.0 |

**Baseline comparison** &nbsp; FP8 led at all four lengths. At 512 tokens, GSQ-RCO IQ3 delivered 12.7% more throughput than Unsloth Q4. At 60K, Unsloth Q4 led GSQ-RCO IQ3 by 7.4%. These gaps reflect different deployments.

Cross-deployment gaps use unrounded median rates. At 512 input tokens FP8 ranged from 455.3 to 496.8 tok/s over three starts and GSQ-RCO IQ3 from 420.7 to 425.0.

### One request at a time, output tokens per second

| Baseline | 512 in | 4K in | 32K in | 60K in |
| --- | ---: | ---: | ---: | ---: |
| GSQ-RCO IQ3 | 128.4 | 106.9 | 49.7 | 32.2 |
| Unsloth IQ3 | 121.6 | 103.0 | 49.8 | 32.9 |
| Unsloth Q4 | 114.9 | 98.6 | 50.4 | 33.7 |
| FP8 | 162.8 | 145.5 | 84.0 | 58.3 |

At concurrency one, FP8 throughput exceeded GSQ-RCO IQ3 by 26.8% at 512 input tokens and 68.9% at 32K.

“Original” means the starting setup for each deployment. The three GGUFs used llama.cpp with MTP off. FP8 started with vLLM and MTP-3 enabled. Engine and cache differences also affect the ranking. NVFP4 was the KV cache format for FP8. There was no separate FP4 weight or full BF16 run.

<details>
<summary>Engine, weight and auxiliary table settings</summary>

All three GGUF setups ran llama.cpp at micro-batch 512 with MTP off. GSQ-RCO IQ3_XXS used a Q8_0 auxiliary table. Unsloth UD-IQ3_XXS and UD-Q4_K_M used their respective IQ4_NL tables. FP8 ran vLLM with a CPU FP8 table, NVFP4 KV, MTP-3, and an 8,192-token budget.

</details>

### First text and GPU memory

Each request had 512 tokens in and 512 out at concurrency eight. TTFT measures the wait for first text. Finish time covers the full reply. p95 is the 95th percentile of the wait times. GPU memory is the median sampled service usage across three runs, including caches.

| Baseline | GPU memory (GiB) | Median TTFT (s) | p95 TTFT (s) | Median finish (s) |
| --- | ---: | ---: | ---: | ---: |
| GSQ-RCO IQ3 | 22.0 | 0.83 | 1.13 | 9.62 |
| Unsloth IQ3 | 24.3 | 0.80 | 1.03 | 10.02 |
| Unsloth Q4 | 30.1 | 0.79 | 0.99 | 10.83 |
| FP8 | 42.0 | 0.50 | 5.74 | 6.91 |

FP8 recorded 0.50 s median TTFT and **5.74 s** at p95. GSQ-RCO IQ3 used 22.0 GiB and recorded **1.13 s** at p95. Section 3 compares tails under two FP8 budgets.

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

| Baseline | Math (200) | Strict JSON (110) | Strict long text (12) |
| --- | ---: | ---: | ---: |
| GSQ-RCO IQ3 | 191 | 85 | 12 |
| Unsloth IQ3 | 191 | 80 | 12 |
| Unsloth Q4 | 184 | 84 | 10 |
| FP8 | 190 | 84 | 10 |

Both IQ3 deployments scored 191/200 in math. GSQ-RCO IQ3 passed five more strict JSON cases. In table order, strict long-document scores were **12, 12, 10 and 10**. Removing Markdown code fences raised all four to **12/12**. Twelve items cannot establish general long-context quality.

The test covered 200 GSM8K math questions, 110 structured questions, and 12 long-document chat questions sequentially. There were four long questions each at about 8K, 32K, and 60K tokens. Strict JSON required a natural stop and a direct parse to the expected object.

[Batch records](data/batches.csv) · [Request timings](data/latency.csv) · [Per-item scores](data/quality.csv)

### Matched MTP controls across all deployments

Multi-token prediction (MTP) proposes tokens for the main model to verify. MTP-3 proposes up to three per step. The number accepted, verification cost and scheduling all affect speed. All four deployments ran MTP-3 in their respective engines.

Each run replayed the same 32 prompts at concurrency eight with 300 input and 300 output tokens each. Each row changes only MTP within one deployment. GGUF used a shared 324K pool in llama.cpp. FP8 used a 64K per-request limit in vLLM.

| Deployment | MTP off (tok/s) | MTP-3 (tok/s) | Change | p95 TTFT, off → on (s) |
| --- | ---: | ---: | ---: | ---: |
| GSQ-RCO IQ3 | 410.0 | 429.9 | +4.9% | 0.730 → 0.787 |
| Unsloth IQ3 | 379.9 | 416.4 | +9.6% | 0.839 → 0.902 |
| Unsloth Q4 | 360.5 | 394.8 | +9.5% | 0.694 → 0.900 |
| FP8 | 401.4 | 436.9 | +8.9% | 0.235 → 2.749 |

With prediction off, GSQ-RCO IQ3 delivered 410.0 tok/s and FP8 delivered 401.4. With MTP-3 on, the FP8 median was 1.6% higher. Its 432.9–443.3 tok/s range overlapped the 428.5–441.9 range for GSQ-RCO IQ3.

**Faster generation and longer waits on FP8.** With 96 requests per arm, MTP cut median time per output token from 19.19 to 14.00 ms and median completion from 5.947 to 5.082 s. The p95 values rose from 0.235 to 2.749 s for TTFT and from 6.070 to 7.185 s for completion.

Server counters showed mean queue time rising from 0.02 to 415.89 ms. KV space fell from 5.02 to 3.89 GiB. Clients waiting over two seconds for first text increased from zero to seven. This test held the budget at 8,192. Section 3 estimates budget gains on a different workload.

![MTP-3 at 300 in and out, throughput plotted against p95 TTFT](figures/mtp.en.svg)

### FP8 prediction gains by input length

FP8, NVFP4 KV, an 8,192-token scheduling budget and 512 output tokens stayed fixed. All three workloads allowed eight simultaneous requests. Shorter runs included replacements, while 32K had a single wave. Compare MTP within a row. Both length and refill opportunities differ across rows.

| Input tokens | Concurrency / requests per run | MTP off (tok/s) | MTP-3 (tok/s) | Change | p95 TTFT, off → on (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 | 8 / 16 | 399.1 | 454.4 | +13.9% | 0.34 → 5.89 |
| 4K | 8 / 16 | 326.1 | 384.1 | +17.8% | 2.58 → 7.84 |
| 32K | 8 / 8 | 128.1 | 124.0 | −3.2% | 21.95 → 28.14 |

**At 32K, MTP-3 reduced throughput 3.2% from 128.1 to 124.0 tok/s.** With MTP off, FP8 still exceeded the original GSQ-RCO IQ3 rate of 61.2 tok/s from the separate fixed-slot deployment test. Inputs and concurrency eight matched. Engine, expert encodings, KV formats and auxiliary tables differed, so the engine effect remains unidentified.

At a fixed 0.95 GPU memory utilization setting, vLLM reported room for 558,694 KV tokens with MTP off and 231,716 with MTP on. The results include changes in memory use and scheduling. The FP8 control stops at 32K.

The original FP8 rate of **490.1** tok/s at 512 input tokens came from three independent starts. The **454.4** here came from three runs on one server, 7.3% lower. The MTP comparison uses 399.1 and 454.4 from the same experiment to limit the effect of variation between launches.

The [matched controls](data/controls.json) use three warm runs per configuration on one server launch. Changes compare median rates. Latencies use nearest-rank percentiles across all three runs.

<a id="iq3-tuning"></a>

## 2. GSQ-RCO IQ3 microbatch size and prediction depth

**With eight fixed 64K slots, MTP provided most of the short-prompt gain. Math fell from 191/200 to 189/200.**

All three configurations use the same **GSQ-RCO IQ3_XXS** weights and upstream llama.cpp CUDA library. The baseline uses micro-batch 512 with MTP off. The second configuration increases only the micro-batch to 1,024. The third adds upstream MTP-3 at the same micro-batch size.

Higher throughput and lower latency are better. TPOT estimates time per output token after the first. For the 512-output tests, throughput gains use the median of three paired changes. Dividing the two displayed throughput medians can yield a different figure.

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

**At concurrency one, MTP helped most on short prompts.** The combined gain over the baseline was 69.9% at 512 tokens, 53.0% at 4K, 23.2% at 32K and 18.2% at 60K.

### Eight concurrent requests, total output tokens per second

| GSQ-RCO IQ3 | 512 in | 4K in | 32K in | 60K in |
| --- | ---: | ---: | ---: | ---: |
| Original | 424.3 | 257.8 | 61.2 | 34.8 |
| Larger batch | 427.6 | 272.1 | 68.9 | 40.1 |
| Larger batch with MTP | 449.1 | 269.4 | 70.8 | 41.2 |

Relative to the original, **increasing the micro-batch alone** raised throughput by **0.6%, 5.8%, 12.5% and 15.4%** at 512, 4K, 32K and 60K. **Increasing the micro-batch and enabling MTP** yielded **5.7%, 4.5%, 15.6% and 18.5%** at the same lengths. Both settings fell below the baseline in one of three runs at 512 input tokens.

</details>

### Draft depth on GSQ-RCO IQ3

The micro-batch was 512, the logical batch 2,048 and the shared pool 324K. Each run used 32 requests at concurrency eight with 300 input and 300 output tokens. Each depth used a separate launch and three runs. This independent sweep uses its own MTP-off baseline of 401.9 tok/s.

| Draft depth | Total tok/s | Change | Median TTFT (s) | p95 TTFT (s) | Median finish (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 401.9 | Baseline | 0.512 | 0.731 | 5.99 |
| 1 | 379.4 | −5.6% | 0.311 | 0.776 | 6.09 |
| 2 | 413.1 | +2.8% | 0.268 | 1.001 | 5.65 |
| 3 | 423.8 | +5.5% | 0.278 | 0.777 | 5.43 |

**Compared with prediction off, depth three cut median TTFT 45.7%. Its p95 TTFT rose by about 46 ms.** Depth one delivered first text earlier but took longer to finish. All four settings passed 85/110 independent strict JSON cases. Six responses differed between depth three and MTP off. One case regressed and another improved.

Depths two and three overlapped across runs at 405.3–429.5 and 403.9–430.5 tok/s. Math was not tested in this sweep.

[Depth sweep and scores](lab/evidence.json) · [Replay instructions](REPRODUCE.en.md#lab-replay)

<a id="fp8-tuning"></a>

## 3. FP8 step budget and tail latency

The only change was a reduction in vLLM’s `max_num_batched_tokens` from 8,192 to 4,096. Both configurations used identical FP8 weights, a 64K context limit, up to eight concurrent sequences, MTP-3 and NVFP4 KV cache.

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

![Empirical TTFT distributions, 48 requests per budget](figures/cdf.en.svg)

#### Client latency and server counters for the same runs

| Step budget | p95 TTFT | Mean queue | Queued over 2 s | KV available | Running / waiting snapshot |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8192 | 5.737 s | 732.97 ms | 6/48 | 3.89 GiB | 7 / 1 |
| 4096 | 0.504 s | 0.06 ms | 0/48 | 4.55 GiB | 8 / 0 |

Mean queue time divides the sum of the per-run counter differences by the request count. In each baseline run two requests spent over two seconds in the queue alone. The snapshots describe observed running and waiting counts at one moment. The budget also changed available cache space, so their individual effects remain intertwined.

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

Both budgets returned identical text on 310 short questions, with 190 correct math answers and 84 correct strict JSON answers. Strict long-text scores were 10 before and 11 after out of 12.

<details>
<summary>Rates for these settings at all four prompt lengths</summary>

Each request generated 512 tokens. Columns give actual input length. Values are aggregate tok/s.

### One request at a time, output tokens per second

| FP8 setting | 512 in | 4K in | 32K in | 60K in |
| --- | ---: | ---: | ---: | ---: |
| Original budget 8,192 | 162.8 | 145.5 | 84.0 | 58.3 |
| Budget 4,096 | 162.9 | 145.3 | 82.4 | 59.9 |

**Single-request gains were inconsistent.** At 512 tokens the median change was +0.1%, with individual runs ranging from -4.3% to +4.8%. At 32K all three runs were slower than the baseline.

### Eight concurrent requests, total output tokens per second

| FP8 setting | 512 in | 4K in | 32K in | 60K in |
| --- | ---: | ---: | ---: | ---: |
| Original budget 8,192 | 490.1 | 385.3 | 125.1 | 73.0 |
| Budget 4,096 | 597.8 | 420.8 | 129.5 | 79.2 |

**Throughput gains varied with prompt length.** The gains were **20.3%** at 512, **9.2%** at 4K, **3.5%** at 32K and **7.3%** at 60K. At 32K, median time per subsequent token increased 47.3%.

</details>

At 512 input tokens, the three throughput gains were 16.9%, 31.3%, and 20.3%. Look for `fp8_base` and `fp8_policy` in the [batch records](data/batches.csv) and [request timings](data/latency.csv).

### Limits of the Triton projection plugin

Some projections in the FP8 model still use BF16. The custom small-batch Triton kernel reuses a weight tile across input rows, computes products and reductions in FP32, and writes BF16 outputs. The vLLM plugin checks the exact shape, falls back to the original operation outside the approved set, and registers a custom operation for the CUDA Graph path.

Eighteen of 20 candidate shapes passed screening. In the full model with 512 input tokens, throughput rose by 1.47% at concurrency one and 1.05% at concurrency eight. With eight concurrent 4K and 32K prompts, it fell by 0.47% and 0.45% respectively. Gains this small are difficult to distinguish from run-to-run variation. The plugin remains optional.

[Projection kernel](projection/skinny.py) · [Plugin](projection/plugin.py) · [Shape tests](data/projection.csv) · [Service comparison](data/projection_service.csv)

<details>
<summary>Does changing only the auxiliary table help Unsloth IQ3 or Q4?</summary>

Only the auxiliary table changes within each row. Weights stay fixed. Each request generates 512 tokens at micro-batch 512. The two rate columns report aggregate tok/s.

| Deployment | Input | Concurrency | Original IQ4_NL | With Q8_0 |
| --- | ---: | ---: | ---: | ---: |
| Unsloth IQ3 | 512 | 1 | 121.57 | 121.49 |
| Unsloth IQ3 | 4K | 8 | 258.04 | 256.86 |
| Unsloth Q4 | 512 | 1 | 114.93 | 114.63 |
| Unsloth Q4 | 4K | 8 | 246.17 | 245.45 |

**The substitution showed no throughput benefit.** All four throughput medians declined by less than 0.5%. There were no separate quality scores for these runs.

</details>

<a id="operators"></a>

## 4. CUDA repacking and fused Triton lookup

**Across six workloads, paired median TTFT reductions ranged from 5.0% to 8.2% at micro-batch 1,024.** These tests used eight fixed 64K slots.

The baseline uses the installed upstream library. The alternative repacks expert weights and loads them through a custom CUDA path. Both use micro-batch 1,024 with MTP and prefix caching off. This comparison is independent of section 2. The gains cannot be added.

### Service test, eight concurrent requests, 4K in and 128 out

| Metric | Original library | 63 tensors repacked |
| --- | ---: | ---: |
| Throughput (tok/s) | 133.4 | 138.0 |
| Median TTFT (s) | 3.16 | 3.00 |
| p95 TTFT (s) | 5.30 | 5.05 |
| Median TPOT (ms) | 29.52 | 29.10 |
| Median finish (s) | 7.56 | 7.31 |
| p95 finish (s) | 7.67 | 7.42 |

**Throughput increased 3.93%, and median TTFT fell by about 155 ms.** With profiling off, throughput rose 4.74%, 3.18% and 3.93% across three runs. A separate Nsight Systems trace measured a 26.8% drop in mean time for the target kernel, which accounts for only part of the request.

The Nsight Systems timeline for GSQ-RCO IQ3 in llama.cpp showed repeated `mul_mat_q` calls. The model file was labeled IQ3_XXS, but the hot kernel's template specified quantization type 21. Matching the GGUF tensor metadata to the engine's type definitions identified 66 expert weight tensors that actually used **IQ3_S**. The target path reached 63 of them during warmup.

#### Nsight Systems capture and validation

![Hotspot attribution at 32K and matched kernel calls at 4K](figures/profile.en.svg)

1. Group the [32K, eight-request trace](lab/evidence.json) by kernel, quantization type and tile width. Of 12,672.03 ms of cumulative kernel time including startup, 46.8% went to quantized matrix products. IQ3_S accounted for 19.3% of the total across 9,639 calls. Concurrent kernels can overlap, so the sum differs from wall time.
2. At 4K in and 128 out, toggle `L40_PAIR_GSQ` in the same build. Capture CUDA Graph nodes after warm-up. The [kernel statistics](data/profiles.json) match type 21 and width 32 across 2,016 calls per path, totaling 682.386 and 499.323 ms. The 63 width-eight calls on each side form a separate group.
3. Turn off profiling and pair the stock library with the repacked path to compare client latency and aggregate throughput.

### Decoding weights once on first use

The original loader looked up codebook entries, restored signs and applied scales for every tile load. A different sign expansion produced inconsistent gains, and a larger lookup table with embedded signs was slower in screening. Since the weights remain fixed, the final design repacks them in GPU read order on first use.

Before scaling, IQ3_S has just 16 possible signed values, the odd integers from −15 to 15. The mapping `q = (v + 15) / 2` assigns each value a unique integer from 0 to 15. For example, −15, −1, 1, and 15 become 0, 7, 8, and 15. The loader recovers the exact original value with `v = 2q − 15`.

On first use, a kernel packs two codes per byte, groups the weights into 128-row tiles, and stores the scale metadata separately. During matrix multiplication, the tile loader uses 128-bit vector loads and expands the signed bytes in parallel in registers. Matrix multiplication, accumulation and activation quantization retain the upstream implementation. The original weights remain available for token-by-token decoding.

### Matrix checks and service timing

**Check the numbers.** The test read gate and down-projection weights from the actual GGUF and varied expert routing, input length, random seed, and tile width. FP32 results matched byte for byte in all 144 independent comparisons.

**Check what ran in the engine.** The test sent eight concurrent requests with 4K input tokens and 128 output tokens each. Nsight recorded 2,016 IQ3_S calls at the same tile width on each path. Mean time per call fell from 338.5 to 247.7 µs, a **26.8% reduction**. That saved about 183 ms of cumulative GPU kernel time across the batch.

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

Median TTFT fell in all four single-request tests. At 4K the saving was about 34 ms, a paired reduction of **5.66%**. At 32K the saving was about 301 ms, based on only two requests per run.

#### Concurrency eight, 128 tokens out

| Input | Original TTFT (ms) | New TTFT (ms) | Original tok/s | New tok/s |
| --- | ---: | ---: | ---: | ---: |
| 512 | 784 | 742 | 334.34 | 337.10 |
| 4K | 3158 | 3003 | 133.37 | 137.99 |

At concurrency eight, throughput increased **1.81%** at 512 tokens and **3.93%** at 4K.

The microbenchmark uses the layer 0 down projection and layer 7 gate projection. Each token routes to eight of 256 experts. Two routing distributions, two seeds, three lengths, and six tile widths give 144 comparisons. After eight warmup launches, CUDA Events time 11 rounds of 18 calls each. Nsight compares dispatch off and on in the same custom library at tile width 32. The separate service benchmark uses the original installed library as its control.

[Microbenchmark timings](data/micro.csv) · [Nsight statistics](data/profiles.json) · [CUDA loader](cuda/pair4.cuh) · [Dispatch guards](cuda/dispatch.cuh)

</details>

### Memory cost of partial and full repacking

At 1,024 tokens and a tile width of 32, the gate projection took 30.7% less time in the microbenchmark. The down projection saved just 0.1%. A second variant kept extra copies of only the gate and up projections. Three fresh rounds rotated all three configurations.

In the paired test, a single 4K prompt with 32 output tokens cut median TTFT from 608 to 574 ms. The three-way rotation below had its own baseline. All prompts were 4K with 32 tokens out at concurrency one and 128 at eight.

| Repacked weights | Extra GPU GiB | Single TTFT (ms) | 8-way rate (tok/s) |
| --- | ---: | ---: | ---: |
| Original library | 0 | 608.1 | 133.04 |
| Gate and up, 34 tensors | 4.52 | 586.4 | 136.11 |
| Add down, 63 tensors | 8.37 | 573.5 | 138.33 |

**Against this experiment’s baseline**, repacking 34 tensors saved 21.8 ms to first text for a single request and increased throughput **2.44%** at concurrency eight. Repacking 63 tensors saved 34.7 ms and increased throughput **3.98%**, at a cost of 8.37 GiB.

Tables show three-run median rates. Gains use the median of changes within each round before rounding. Dividing displayed rates can give a different result.

The final 29 tensors cost an additional 3.85 GiB for about 13 ms of savings. In the paired test, TTFT on the first warm-up request increased from 428 to 454 ms. Repacking 34 tensors leaves more memory available for long prompts.

The [dispatcher](cuda/dispatch.cuh) allocates 8,192 [tiles](cuda/pair4.cuh) of 17,408 bytes per target tensor. All 63 copies occupy 8,568 MiB, matching the difference between 32,003 and 23,435 MiB in the [device samples](data/batches.csv). Requests share the copies. Decode retains the original weights. See [warm-up timings](data/startup.json).

The implementation assumes immutable weights on one GPU. It falls back to the upstream path when memory headroom is insufficient, a copy is missing during graph capture, or the shape is unsupported. Copies live until process exit. Hot-swapping weights is unsupported.

A separate test checked the CUDA change. The original library and both optimized variants produced identical text for 110 structured questions and 12 long-document questions, **including the 25 answers the original got wrong**. With concurrent requests, even repeated runs of the same configuration can differ. Exact matrix outputs are useful numerical evidence, but they cannot guarantee identical concurrent conversations.

<details>
<summary>Concurrent quality tests</summary>

In two runs at concurrency eight, the original CUDA library scored 84 and 83 on the short questions, and the full optimized library scored 84 and 84. On 24 inventory questions with 3,961 input tokens each, the scores were 23 and 23 for the original and 24 and 23 for the full variant. [Per-item scores and output hashes](data/quality.csv)

</details>

### Repacking with a shared pool and a 2,048-token microbatch

**The 3.98% throughput gain for 63 repacked tensors was measured in the three-arm test with micro-batch 1,024 and eight fixed 64K slots.** At the same 4K input, 128 output and concurrency eight, the shared 324K pool with micro-batch 2,048 yielded median rates of 131.6 tok/s for stock and 130.5 for repacking. The repacked median was 0.8% lower and memory use rose 8.4 GiB. The 40K runs used stock kernels.

**The three-run ranges overlap, so the evidence does not establish a consistent slowdown.** Stock ranged from 127.6 to 132.1 tok/s and repacking from 113.0 to 133.8. Both the micro-batch and the context layout changed between experiments, leaving their individual effects unresolved.

### GGUF tables in a single vLLM layer

A Qwen4 embedding layer in vLLM ran both table formats. Each token looks up 16 rows of 128 values. The staged path copies compressed rows into an intermediate tensor before unpacking and dequantizing. A fused Triton kernel uses 64-bit offsets to read rows and writes BF16 values directly, removing the intermediate copy.

| Table | Tokens | Staged (µs) | Fused (µs) | Time saved |
| --- | ---: | ---: | ---: | ---: |
| GSQ-RCO IQ3 · Q8_0 | 8 | 4.134 | 1.293 | 68.7% |
| GSQ-RCO IQ3 · Q8_0 | 512 | 6.392 | 2.473 | 61.3% |
| GSQ-RCO IQ3 · Q8_0 | 4096 | 42.784 | 22.336 | 47.8% |
| Unsloth IQ3 · IQ4_NL | 8 | 4.460 | 1.414 | 68.3% |
| Unsloth IQ3 · IQ4_NL | 512 | 5.998 | 2.491 | 58.5% |
| Unsloth IQ3 · IQ4_NL | 4096 | 31.610 | 16.614 | 47.4% |

**Fusion cut lookup time by 47.4% to 68.7%.** Both formats matched the independent gguf-py decoder exactly over 9,453,568 BF16 values each.

Both tables contained 160,003,584 rows. The full Q8_0 and IQ4_NL tables occupied 20.27 and 10.73 GiB respectively. The test used vLLM’s `Qwen4ExpNGramEmbedding.compute_ngram_ids` and `forward` and checked CPU and GPU row IDs. Timing used identical IDs, packed weights and decoding formulas. The staged path ran `torch.index_select` followed by Triton. CUDA Graph replay cycled through 16 input sets, alternating the order of the two paths for 16 paired samples per shape. Times are medians. Short inputs may hit the GPU cache.

**Timing boundary.** Both paths use identical packed rows and indices. Timings cover a single layer’s lookup, decoding and output stores, excluding row-ID computation, weight loading and all other layers.

[Triton implementation](lab/packed_ple.py) · [Validation and timing](lab/bench_ple.py) · [Reproduction](REPRODUCE.en.md#lookup)

<a id="admission"></a>

## 5. Admission policies and scored mixed traffic

The FP8 service kept MTP-3 and a 4,096-token scheduling budget fixed. Only the admission policy changed. Each four-second replay sent 16 short prompts of 512 tokens and four long prompts of 32K, all with 128 output tokens. Across three runs, 48 short requests had **2 seconds to start and 5 seconds to finish**, including queue time.

| Policy | On time | Short TTFT p95 (s) | Short finish p95 (s) | Long finish p95 (s) | Total tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 0 | 11.30 | 12.99 | 13.21 | 155.3 |
| One long | 11 | 2.79 | 7.06 | 15.11 | 141.4 |
| Short priority | 48 | 0.29 | 2.38 | 17.86 | 139.5 |

**Short-request compliance rose from 22.9% to 100%, a gain of 77.1 percentage points.** Against the one-long-request limit, short priority reduced short p95 completion time by 66.3% (4.68 s) and increased long p95 completion time by 18.2% (2.75 s). Aggregate throughput fell from 141.4 to 139.5 tok/s.

Short request 14 in run two arrived at 3.5 s and generated 128 tokens.

**For the same short request, TTFT fell from 1.76 to 0.13 s and completion time from 6.35 to 1.84 s.**

![Time to first text and completion for the 14th short request in the second run](figures/timeline.en.svg)

### Admission policy

Short requests enter the engine immediately. Prompts of at least 32K wait until no short request remains active and 0.4 s have passed since the last short arrival. The [replay script](tools/replay.py) caps deliberate delay at 7 s per long request. Engine queuing may still occur after release.

### Short-response deadlines and correctness

The chat tests use questions with reference answers and allow natural stopping. Each set has 48 questions, scored both with and without timing constraints.

Chat tests short priority. The holdout tests adaptive switching. Questions and policies differ, so compare changes only within each set.

| Set | Policy | Correct on time | Total correct (no deadline) | Long p95 (s) |
| --- | ---: | ---: | ---: | ---: |
| Chat | One long at a time | 21 | 34 | 8.73 |
| Chat | Short priority | 35 | 35 | 14.58 |
| Holdout | One long at a time | 25 | 41 | 8.91 |
| Holdout | Adaptive | 40 | 40 | 14.17 |

On the 48 chat questions, short priority raised the on-time correct count from 21 to 35, a gain of 14 answers (+29.2 percentage points).

**On the 48 holdout questions, adaptive switching delivered 15 more correct answers on time (25 → 40, +31.3 percentage points) and one fewer correct answer overall (41 → 40).** The policy uses recent arrival gaps to decide when to prioritize short replies. Long-request p95 completion rose from 8.91 to 14.17 s.

<details>
<summary>Check the example above, run order, and queue implementations</summary>

The chart uses `scenario=fixed`, `run=2` and zero-based `id=13` in the [request records](data/traffic.csv). This request met the first-text deadline but missed the completion deadline under the one-long limit. The second segment spans first text through completion.

The three policies rotated through the same warm service over three runs. Each run contained only 16 short and four long requests. With nearest-rank percentiles, each group's p95 is its maximum for that run. The table reports the median of those three values. Fixed-length generation and natural chat use different inputs and have separate controls.

[FIFO limiter](serving/fifo.py) · [Short-request priority](serving/admission.py) · [Adaptive policy](serving/switching.py) · [Replay client](tools/replay.py)

</details>

<a id="capacity"></a>

## 6. Shared context capacity and prefix reuse

**This experiment used a separate shared 324K pool** with 331,776 positions across eight slots. A request could exceed the original 64K slot limit. The first two rows cover three runs each. The last row is a single probe. Rates include prefill.

| Input | Output | Concurrency | Median TTFT (s) | Median finish (s) | Total tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 300 | 300 | 8 | 0.54 | 5.98 | 399.2 |
| 512 | 512 | 8 | 0.52 | 9.94 | 413.2 |
| 330,752 | 512 | 1 | 79.79 | 85.31 | 6.0 |

**The 399.2 tok/s result used only 300 input tokens per request.** A single 323K prompt took 79.79 seconds to produce first text. Generation averaged about 93 tok/s after prefill and 6.0 tok/s across the full request.

### Microbatch sizes for eight 40K prompts

GSQ-RCO IQ3 used stock llama.cpp, Q8_0 KV, no MTP and no prefix reuse. Each request read 40,960 tokens and generated 300. Together they used 330,080 of the 331,776 positions in the 324K pool. The micro-batch caps how many tokens the engine processes in one physical batch.

| Batch / micro-batch | Total tok/s | Median TTFT (s) | p95 TTFT (s) | Median finish (s) | GPU GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2048 / 512, baseline | 28.05 | 40.26 | 79.45 | 83.70 | 20.7 |
| **2048 / 2048** | **37.25** | **29.48** | **58.33** | **62.85** | **27.9** |
| 4096 / 4096 | 36.26 | 30.82 | 58.67 | 65.39 | 37.2 |

**Raising just the micro-batch from 512 to 2,048 lifted throughput 32.8%. Median TTFT fell 26.8%, p95 TTFT fell 26.6% and median completion time fell 24.9%.** Memory use rose by about 7.3 GiB. A typical request still waited nearly half a minute for first text.

Each configuration ran on a separate server. Three 4K-input, 128-output batches preceded three 40K batches of eight requests. Changes compare median rates. Latency pools 24 requests per configuration. Memory is the median of sampled per-run peaks. All three settings passed 86/110 short JSON cases in a separate run, with identical hashes for all 110 responses at micro-batches 512 and 2,048. This check does not measure accuracy at 40K.

The 110 prompts, order and expected answers match the baseline and depth tests exactly. Configurations and runs differ. The one-item difference between 85/110 and 86/110 cannot be attributed to the micro-batch.

**Why 2,048?** At 4K input, micro-batches of 512, 1,024, 2,048 and 4,096 yielded 114.9, 129.0, 131.6 and 133.2 tok/s. At 40K the top two differed by only 2.7%, with 2,048 using about 9.3 GiB less memory. A micro-batch of 4,096 also required changing the logical batch. Only the first two rows isolate the micro-batch.

| 40K input | Run 1 | Run 2 | Run 3 | Median TPOT (ms) |
| --- | ---: | ---: | ---: | ---: |
| 2048 / 512 | 31.43 | 28.04 | 28.05 | 115.76 |
| 2048 / 2048 | 39.41 | 37.06 | 37.25 | 91.15 |
| 4096 / 4096 | 39.06 | 36.26 | 36.03 | 93.72 |

Run columns show total tok/s. **Median TPOT also fell 21.3% at 2,048.** The first run was faster in each process. These results favor trying 2,048 first. Establishing a consistent lead over 4,096 would require independent restarts.

[Timings and settings](lab/evidence.json) · [Replay and scoring](REPRODUCE.en.md#lab-replay)

### Prefix reuse on repeated questions

The capacity probe used micro-batch 512. The separate chat test below compares full recomputation with prefix reuse, using a shared 324K pool, batch 2,048, micro-batch 1,024 and MTP off.

| Same 323K document | Tokens reused | Recomputed | Full TTFT (s) | Cached TTFT (s) |
| --- | ---: | ---: | ---: | ---: |
| Change last question | 329,782 | 1,029 | 66.65 | 0.46 |
| Append one turn | 330,819 | 36 | 66.80 | 0.20 |
| Edit the start | 0 | 330,810 | 66.83 | 66.39 |

**Changing only the final question cut time to first text by 66.19 s, a 99.3% reduction.** The server reused 329,782 tokens and recomputed 1,029. Editing the beginning eliminated reuse and left a wait of about 66 seconds. Across three 60K documents, median TTFT fell from 9.54 to 0.27 s.

After editing the start, fresh and cache-enabled TTFT were 66.83 and 66.39 s. With zero reused tokens, the single 0.44 s difference provides no evidence of a cache benefit.

On a harder task that required combining values across turns, cached and fully recomputed requests both scored 0/4. Reusing a prefix saved the cost of reading it again. Reasoning across turns still needs a separate test.

[Shared capacity measurements](data/capacity.json) · [Changed questions, document edits, and extra turns](data/cache.csv)

### Choosing a configuration

| Workload | Starting setup | Measured result | Limit |
| --- | --- | --- | --- |
| Background, 8 × 40K in, 300 out | GSQ-RCO IQ3, shared 324K, batch and micro-batch 2,048, MTP off | 37.25 tok/s, median TTFT 29.48 s, median finish 62.85 s | 24 requests per setting. Accuracy at 40K remains untested. |
| Interactive, eight concurrent, 512 in and out | FP8, MTP-3, 4,096 tokens per step | 597.8 tok/s, median TTFT 0.290 s, p95 TTFT 0.504 s | At 32K median TPOT rose 47.3%. |
| Follow-ups on a 323K document | GSQ-RCO IQ3, shared 324K, micro-batch 1,024. Keep the prefix and change only the final question | TTFT fell from 66.65 to 0.46 s | One document. Both modes scored 0/4 on cross-turn totals. |
| 16 short requests mixed with 4 long ones | FP8, budget 4,096, MTP-3, short priority. Defer long arrivals by at most 7 s | 48/48 short requests on time, long p95 finish 17.86 s | Long p95 rose 2.75 s and total throughput fell. |

Each row has its own baseline. **Gains cannot be added.** Short requests must start within 2 s and finish within 5 s. The arrival pattern was synthetic. Replay actual traffic before deployment.

**Comparing FP8 tail latency.** With MTP-3, eight concurrent requests and 512 tokens in and out, lowering the budget from 8,192 to 4,096 cut p95 TTFT from 5.737 to 0.504 s. The 2.749 s value came from the separate MTP test at 300 in, 300 out and budget 8,192. It cannot serve as the baseline for this budget change.

**Limits and negative results**　FP8 lost 3.2% with MTP-3 at 32K. Throughput with the Triton projection plugin was 0.47% lower at 4K and 0.45% lower at 32K. Repacking at micro-batch 2,048 with shared KV had a 0.8% lower median with overlapping three-run ranges. Fused lookup covers one layer. Strict long-text quality used only 12 cases, and the 40K timing run has no corresponding long-text grade. This single-GPU study cannot predict production or multi-GPU performance.

### Environment and verification

The model, GSQ-RCO and Unsloth quantization, inference engines and MTP implementation come from upstream projects. This repository implements CUDA weight repacking and dispatch, a fused Triton embedding lookup, a Triton projection plugin, request admission policies, streaming benchmarks and metric verification. Tests cover one GPU and controlled replays. Multi-GPU communication and production traffic remain untested.

<details>
<summary>Hardware, software, sample counts, timing, and statistics</summary>

- **Hardware.** SM89, 46,068 MiB visible GPU memory, 300 W power limit, unlocked clocks. EPYC 9K84 with 48 logical CPUs and about 185 GiB RAM visible to the VM.
- **Software.** llama.cpp b13084, vLLM 0.35.0rc1.dev707, PyTorch 2.14.0, Triton 3.8.0, NVCC 13.0.88, driver 580.126.20.
- **Workloads.** 1K means 1,024 tokens. Standard request limit 64K. Deployment and auxiliary-table comparisons included 1,593 requests. The two CUDA experiments included 348 and 252. Mixed traffic added 480. Fixed-length tests used pretokenized synthetic prompts, temperature zero, and no cross-request prefix reuse. Warm local HTTP timings exclude model loading, tokenization, and public network latency.
- **Timing.** TTFT starts at submission and ends at the first nonempty text chunk. TPOT estimates the interval between output tokens by dividing the time from first to last text by output tokens minus one. A chunk can contain multiple tokens. E2E runs from submission through response completion. Aggregate throughput divides total output tokens by batch wall time, including prefill, queuing, generation, and drain.
- **Statistics.** Rates are medians of three runs. Deployment tuning and CUDA pair tests use the median of paired changes. MTP controls, depth and 324K micro-batch sweeps compare median rates and pool latencies. Deployment latency percentiles pool requests across runs. CUDA and mixed-traffic results use the median of the three per-run percentiles. With nearest-rank percentiles and at most 16 observations, p95 is the maximum of that run.

For the FP8 budget test, p95 is the 46th of 48 pooled short requests. For mixed traffic, it is the maximum of the 16 short requests per run.

</details>

Run `python -m tools.analyze` and `python lab/verify_results.py` at the repository root to recompute the main results from the published data without a GPU. The [reproduction guide](REPRODUCE.en.md) covers commands, inputs, and the limits of independent verification.
