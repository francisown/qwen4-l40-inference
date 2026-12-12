# Optimizing Qwen4 on a single NVIDIA L40

[中文](REPORT.md) · **English**　|　[Project overview](README.en.md) · [Reproduction guide](REPRODUCE.en.md) · [English PDF](reports/Qwen4-L40.en.pdf)

**Qwen4-35B-A3B　·　1 × NVIDIA L40　·　December 2026**

The 14th short request arrived 3.5 seconds into a traffic replay. Its 512-token prompt shared a GPU with four 32K-token documents. The first text appeared after 1.76 seconds. The reader then waited another 4.59 seconds for the rest of the answer.

I changed when long prompts could enter the engine. With the same prompt and the same 128-token output budget, **the entire answer arrived in 1.84 seconds**.

![Time to first text and completion for the 14th short request in the second run](figures/timeline.en.svg)

I followed a request from the queue to the GPU. 1K means 1,024 tokens. Each row compares one change with its own control at the same load. Throughput counts output tokens per second across the batch. Time to first text (TTFT) starts at submission.

| Change | Workload and metric | Control | After | Trade-off |
|---|---|---:|---:|---|
| Let short replies finish | FP8 mixed traffic, short replies on time | 11/48 | **48/48** | Long p95 completion rose 2.75 s |
| Halve the step budget | FP8, 512 in and out, concurrency 8 | 490.1 tok/s | **597.8 tok/s** | Slower streaming at 32K |
| Repack 63 tensors in CUDA | GSQ-RCO IQ3, 4K in, 32 out, single TTFT | 608 ms | **574 ms** | 8.37 GiB extra GPU memory |

## 1. Does a faster reply mean a faster service?

### Define what counts as on time

I replayed four seconds of traffic against a warm FP8 service. Four short prompts and one long document arrived each second, for a total of 16 short and four long requests per run. Every request generated 128 tokens. A short request had to meet two targets, **first text within two seconds and completion within five**. Both timers included time in the admission queue.

Sending everything straight to the engine gave the highest aggregate throughput. Over three runs, zero short requests met both targets. I then added a FIFO queue that allowed only one long request at a time in the backend. Of the 48 short requests, 19 started displaying text within two seconds. Eight of those still missed the completion deadline. The opening example was one of the eight.

### Change when long prompts enter the engine

Short requests go straight through. For prompts of at least 32K tokens, my queue watches for a burst of short arrivals. It gives active short replies time to finish and waits for 0.4 seconds without a new short arrival before releasing long work. A seven-second age limit prevents the policy from deferring a long request indefinitely. The engine can still queue it after release.

| Admission | On time | Short TTFT p95 (s) | Short E2E p95 (s) | Long E2E p95 (s) | Total tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 0/48 | 11.30 | 12.99 | 13.21 | 155.3 |
| One long at a time | 11/48 | 2.79 | 7.06 | 15.11 | 141.4 |
| Short priority | **48/48** | **0.29** | **2.38** | 17.86 | 139.5 |

Compared with the one-long-request limit, short-request priority cut p95 time to first text from 2.79 to 0.29 seconds. Long requests took an extra 2.75 seconds at p95. **I would use this policy when the short requests are interactive and the documents are background jobs.** If both groups are waiting at the screen, I would set a deadline for long requests as well and evaluate both together.

### How many correct answers arrived on time?

I replaced fixed-length generation with scored chat tasks, let the model stop naturally, and added jitter to the arrival schedule. In the first set of 48 short questions, short-request priority raised the number of correct answers delivered on time from 21 to 35.

I also implemented a policy that uses the gap between recent short arrivals to decide when to give short requests priority. The aim was to let documents through sooner during quiet periods. On a separate set of 48 short questions, the number of correct answers delivered on time rose from 25 to 40 compared with the corresponding FIFO baseline. Without the deadline, the number correct went from 41 to 40. Long-request p95 completion rose from 8.91 to 14.17 seconds. The main gain was **when correct answers arrived**.

<details>
<summary>Check the opening example, run order, and queue implementations</summary>

The chart uses `scenario=fixed`, `run=2`, `id=13` in the [request records](data/traffic.csv). IDs start at zero. I picked this request to illustrate a reply that met the first-text target but missed the completion deadline. The second segment covers the entire period from first text to completion, including ongoing generation. The aggregate results include every short request.

The three policies rotated through the same warm service over three runs. Each run contained only 16 short and four long requests. With nearest-rank percentiles, each group's p95 is its maximum for that run. The table reports the median of those three values. Fixed-length generation and natural chat use different inputs and have separate controls.

[FIFO limiter](serving/fifo.py) · [Short-request priority](serving/admission.py) · [Adaptive policy](serving/switching.py) · [Replay client](tools/replay.py)

</details>

## 2. An extra 108 output tokens per second in vLLM

To isolate engine scheduling from competition between long and short requests, I switched to prompts of equal length. Before generating an answer, the model processes the prompt in a phase called prefill. The number of tokens the engine can schedule in a step affects how requests share that processing time.

I held the FP8 weights, 64K request limit, eight running sequences, MTP-3, and NVFP4 KV cache constant. I changed only `max_num_batched_tokens`, from 8,192 to 4,096. With eight concurrent requests, each with 512 tokens in and 512 out, median aggregate throughput rose from **490.1 to 597.8 tok/s**. The median of the three paired gains was 20.3%.

**The biggest improvement was for the people who waited the longest.** With the original budget, two requests in each run waited more than two seconds for the first text. With the smaller budget, none did. P95 time to first text fell from 5.74 to 0.50 seconds. The first run also showed why it is worth checking individual runs. Its median time to first text rose from 0.25 to 0.50 seconds, even as the tail improved.

### Why I would keep both settings available

With 32K-token prompts, throughput rose only from 125.1 to 129.5 tok/s. Median time per output token increased from 17.49 to 25.77 ms. A person reading the stream would see new text arrive more slowly. I would start at 4,096 for short questions. For long documents where people read as the answer streams, I would keep 8,192 in the comparison and measure both token cadence and completion time.

Each request generated 512 tokens at concurrency eight. Arrows compare budgets of 8,192 and 4,096. TPOT estimates the average interval per output token after the first. p50 is the median and p95 describes the slower end of the sample.

| Input | Total tok/s | TTFT p50 s | TTFT p95 s | TPOT p50 ms | Completion p95 s |
|---|---:|---:|---:|---:|---:|
| 512 | 490.1 → 597.8 | 0.50 → 0.29 | 5.74 → 0.50 | 12.60 → 12.26 | 11.89 → 7.99 |
| 4K | 385.3 → 420.8 | 1.33 → 0.87 | 7.48 → 2.72 | 14.81 → 15.17 | 15.75 → 11.79 |
| 32K | 125.1 → 129.5 | 11.35 → 11.81 | 27.68 → 27.55 | 17.49 → 25.77 | 32.73 → 31.60 |
| 60K | 73.0 → 79.2 | 26.20 → 22.18 | 52.65 → 47.83 | 27.58 → 39.03 | 56.88 → 52.01 |

<details>
<summary>Run-by-run throughput changes and measurements</summary>

At 512 input tokens, the three throughput gains were 16.9%, 31.3%, and 20.3%. Look for `fp8_base` and `fp8_policy` in the [batch records](data/batches.csv) and [request timings](data/latency.csv).

</details>

### An optimization I left off by default

Some projections in the FP8 model still use BF16. I wrote a small-batch Triton kernel that reuses a weight tile across input rows, computes products and reductions in FP32, and writes BF16 outputs. The vLLM plugin checks the exact shape, falls back to the original operation outside the approved set, and registers a custom operation for the CUDA Graph path.

Eighteen of 20 candidate shapes passed screening. In the full model with 512 input tokens, throughput rose by 1.47% at concurrency one and 1.05% at concurrency eight. With eight concurrent 4K and 32K prompts, it fell by 0.47% and 0.45% respectively. Gains this small are difficult to distinguish from run-to-run variation. I kept the plugin optional.

[Projection kernel](projection/skinny.py) · [Plugin](projection/plugin.py) · [Shape tests](data/projection.csv) · [Service comparison](data/projection_service.csv)

## 3. A CUDA kernel took 26.8% less time. What did the user save?

While profiling the GSQ-RCO IQ3 deployment in llama.cpp, I saw repeated `mul_mat_q` calls in the Nsight Systems timeline. The model file was labeled IQ3_XXS, but the hot kernel's template specified quantization type 21. Matching the GGUF tensor metadata to the engine's type definitions identified 66 expert weight tensors that actually used **IQ3_S**. The target path reached 63 of them during warmup.

### Decode static weights once

The original loader looked up codebook entries, restored signs, and applied scales every time it loaded a tile. I tried a different sign expansion and a larger lookup table with the signs folded in. The first approach gave inconsistent gains. The second ran slower in screening. Since the weights remain fixed for the lifetime of this service, I tried preparing them in the order the GPU would read them.

Before scaling, IQ3_S has just 16 possible signed values, the odd integers from −15 to 15. The mapping `q = (v + 15) / 2` assigns each value a unique integer from 0 to 15. For example, −15, −1, 1, and 15 become 0, 7, 8, and 15. The loader recovers the exact original value with `v = 2q − 15`.

I implemented two pieces of CUDA code. On first use, a kernel packs two codes per byte, groups the weights into 128-row tiles, and stores the scale metadata separately. During matrix multiplication, the tile loader uses 128-bit vector loads and expands the signed bytes in parallel in registers. I retained the upstream matrix multiplication, accumulation, and activation quantization. The original weights remain available for token-by-token decoding.

### Follow the change from a matrix to a full request

**Check the numbers.** I read gate and down-projection weights from the actual GGUF and varied expert routing, input length, random seed, and tile width. FP32 results matched byte for byte in all 144 independent comparisons.

**Check what ran in the engine.** I sent eight concurrent requests with 4K input tokens and 128 output tokens each. Nsight recorded 2,016 IQ3_S calls at the same tile width on each path. Mean time per call fell from 338.5 to 247.7 µs, a **26.8% reduction**. That saved about 183 ms of cumulative GPU kernel time across the batch.

**Turn the profiler off and measure the user experience.** On the same eight-request workload, aggregate throughput rose from 133.4 to 138.0 tok/s, a median paired gain of **3.93%**. For a single 4K prompt with 32 output tokens, time to first text fell from **608 to 574 ms**. Each subsequent token still took about 8 ms. Most of the benefit came while reading the prompt. That phase accounts for a smaller share of the total as answers get longer.

![Reduction in time to first text across six workloads, with the range of three paired runs](figures/ttft.en.svg)

<details>
<summary>Six service workloads and the kernel validation protocol</summary>

The micro-batch was 1,024 with MTP and prefix reuse off. Arrows compare the installed library with the custom library that repacked 63 tensors. Each run used 12, 12, 8, 16, 8, and 2 requests respectively in the order below.

| Input / output / concurrency | TTFT p50 ms | TTFT p95 ms | TPOT p50 ms | Completion p95 ms | Total tok/s |
|---|---:|---:|---:|---:|---:|
| 256 / 32 / 1 | 111 → 102 | 115 → 106 | 7.60 → 7.60 | 351 → 341 | 92.2 → 94.8 |
| 512 / 32 / 1 | 133 → 124 | 134 → 124 | 7.70 → 7.70 | 374 → 364 | 85.8 → 88.2 |
| 4K / 32 / 1 | 608 → 574 | 612 → 579 | 8.09 → 8.06 | 863 → 829 | 37.2 → 38.7 |
| 512 / 128 / 8 | 784 → 742 | 950 → 910 | 17.96 → 17.70 | 3392 → 3300 | 334.3 → 337.1 |
| 4K / 128 / 8 | 3158 → 3003 | 5301 → 5047 | 29.52 → 29.10 | 7675 → 7418 | 133.4 → 138.0 |
| 32K / 32 / 1 | 5097 → 4796 | 5124 → 4830 | 8.40 → 8.39 | 5386 → 5092 | 5.95 → 6.30 |

The microbenchmark uses the layer 0 down projection and layer 7 gate projection. Each token routes to eight of 256 experts. Two routing distributions, two seeds, three lengths, and six tile widths give 144 comparisons. After eight warmup launches, CUDA Events time 11 rounds of 18 calls each. Nsight compares dispatch off and on in the same custom library at tile width 32. The separate service benchmark uses the original installed library as its control.

[Microbenchmark timings](data/micro.csv) · [Nsight statistics](data/profiles.json) · [CUDA loader](cuda/pair4.cuh) · [Dispatch guards](cuda/dispatch.cuh)

</details>

### Is 34 ms worth another 8 GiB?

At 1,024 tokens and a tile width of 32, the gate projection took 30.7% less time in the microbenchmark. The down projection saved just 0.1%. I built a second variant that kept extra copies of only the gate and up projections, then rotated three configurations through three fresh rounds.

| Weights repacked | Extra memory | 4K single-request TTFT | 4K total rate at concurrency 8 |
|---|---:|---:|---:|
| Original library | 0 | 608.1 ms | 133.04 tok/s |
| Gate and up, 34 tensors | 4.52 GiB | 586.4 ms | 136.11 tok/s |
| Gate, up, and down, 63 tensors | 8.37 GiB | 573.5 ms | 138.33 tok/s |

Single requests generated 32 tokens. Each of eight concurrent requests generated 128. This three-way experiment has its own original-library baseline, separate from the two-way comparison above.

**The last 29 tensors cost another 3.85 GiB and saved about 13 ms.** For a resident model with memory to spare, I would try the 34-tensor variant first. If long contexts need that memory for KV cache, I would keep the original library. There is also an initialization cost. In the two-way experiment, time to first text on the first warmup request rose from 428 to 454 ms.

The implementation assumes immutable weights on one GPU. It falls back to the upstream path when memory headroom is insufficient, a copy is missing during graph capture, or the shape is unsupported. Copies live until process exit. Hot-swapping weights is unsupported.

## 4. Change the quantization or tune the deployment?

### Short prompts and long documents favor different choices

I compared four deployments on identical prompts with 512 output tokens each. At concurrency eight with 512 input tokens, GSQ-RCO IQ3 ran about 13% faster than Unsloth Q4. At 60K input tokens, Q4 led by about 7%. The FP8 deployment had the highest throughput in this comparison. Even with the tuned budget, median time to first text at 60K was **22.18 seconds**.

The deployments differ in their engines, auxiliary tables, and cache formats as well as their weight formats. I use these comparisons to choose a deployment. To attribute a gain to a specific change, I keep the weights fixed.

Each cell gives single-request throughput / aggregate throughput at concurrency eight in tok/s. Original means the quantized setup before tuning. The GGUFs use mixed quantization. Q4 names a weight format. NVFP4 is the KV cache format in the FP8 deployment. No separate FP4-weight or full-model BF16 baseline was tested.

| Deployment | 512 | 4K | 32K | 60K |
|---|---:|---:|---:|---:|
| GSQ-RCO IQ3 | 128.4 / 424.3 | 106.9 / 257.8 | 49.7 / 61.2 | 32.2 / 34.8 |
| Unsloth IQ3 | 121.6 / 409.5 | 103.0 / 258.0 | 49.8 / 63.3 | 32.9 / 36.1 |
| Unsloth Q4 | 114.9 / 376.4 | 98.6 / 246.2 | 50.4 / 64.8 | 33.7 / 37.3 |
| FP8 | 162.8 / 490.1 | 145.5 / 385.3 | 84.0 / 125.1 | 58.3 / 73.0 |

<details>
<summary>Engines, auxiliary tables, and caches for each baseline</summary>

All three GGUF setups ran llama.cpp at micro-batch 512 with MTP off. GSQ-RCO IQ3_XXS used a Q8_0 auxiliary table. Unsloth UD-IQ3_XXS and UD-Q4_K_M used their respective IQ4_NL tables. FP8 ran vLLM with a CPU FP8 table, NVFP4 KV, MTP-3, and an 8,192-token budget.

</details>

### Which setting should change first on GSQ-RCO IQ3?

With the upstream CUDA library, I raised the micro-batch from 512 to 1,024. At 32K input tokens and concurrency eight, throughput rose from 61.2 to 68.9 tok/s and time to first text fell from 26.24 to 22.40 seconds. Throughput gains across the three runs ranged from 12.4% to 12.8%. For long documents, I would test this first. It requires no extra copies of the weights.

For a single request with 512 tokens in and 512 out, a larger micro-batch made little difference. Adding the upstream MTP-3 speculative decoding path raised throughput from the original 128.4 to 218.1 tok/s. The first text took slightly longer, 138 ms versus 130 ms, but each subsequent token took 4.42 ms instead of 7.53 ms. The reader got the complete answer sooner.

<details>
<summary>Separate effects of micro-batching and MTP</summary>

Each request generated 512 tokens. All three columns report tok/s on the same weights and upstream CUDA implementation.

| Input and concurrency | Original, micro-batch 512 | Micro-batch 1024 | Micro-batch 1024 with MTP-3 |
|---|---:|---:|---:|
| 512, single request | 128.4 | 128.3 | 218.1 |
| 512, concurrency 8 | 424.3 | 427.6 | 449.1 |
| 4K, concurrency 8 | 257.8 | 272.1 | 269.4 |
| 32K, concurrency 8 | 61.2 | 68.9 | 70.8 |
| 60K, concurrency 8 | 34.8 | 40.1 | 41.2 |

</details>

## 5. Did answers change?

Changing only the IQ3 micro-batch or only the FP8 token budget preserved the exact text of all 310 short answers against the respective baseline. With MTP, the IQ3 math score moved from 191/200 to 189/200. Where correctness matters, I would rerun the decision on representative tasks before accepting that trade.

I checked the CUDA change separately. The original library and both optimized variants produced identical text for 110 structured questions and 12 long-document questions, **including the 25 answers the original got wrong**. With concurrent requests, even repeated runs of the same configuration can differ. Exact matrix outputs are useful numerical evidence, but they cannot guarantee identical concurrent conversations.

I ran 200 GSM8K math questions, 110 structured questions, and 12 long-document chat questions sequentially. There were four long questions each at about 8K, 32K, and 60K tokens. Strict JSON required a natural stop and a direct parse to the expected object.

| Configuration | Math / 200 | Structured / 110 | Long / 12 |
|---|---:|---:|---:|
| GSQ-RCO IQ3 original | 191 | 85 | 12 |
| GSQ-RCO IQ3 larger micro-batch | 191 | 85 | 12 |
| GSQ-RCO IQ3 larger micro-batch with MTP | 189 | 85 | 12 |
| Unsloth IQ3 | 191 | 80 | 12 |
| Unsloth Q4 | 184 | 84 | 10 |
| FP8 original | 190 | 84 | 10 |
| FP8 budget 4096 | 190 | 84 | 11 |

After stripping Markdown code fences, all deployments scored 12/12 on the long questions. Formatting accounted for some failures. This small set cannot establish a general accuracy ranking.

<details>
<summary>Two concurrent quality runs and per-item records</summary>

In two runs at concurrency eight, the original CUDA library scored 84 and 83 on the short questions, and the full optimized library scored 84 and 84. On 24 inventory questions with 3,961 input tokens each, the scores were 23 and 23 for the original and 24 and 23 for the full variant. [Per-item scores and output hashes](data/quality.csv)

</details>

### What does “324K context, concurrency eight, 300 tok/s” mean?

I configured a 324K context pool shared by eight GSQ-RCO IQ3 slots. The short workloads each ran three times. The last row is one document that filled most of the pool. Throughput includes the time spent processing the prompt.

| Input per request | Output | Concurrency | TTFT p50 | E2E p50 | Total throughput |
| --- | ---: | ---: | ---: | ---: | ---: |
| 300 | 300 | 8 | 0.54 s | 5.98 s | 399.2 tok/s |
| 512 | 512 | 8 | 0.52 s | 9.94 s | 413.2 tok/s |
| 330,752 | 512 | 1 | 79.79 s | 85.31 s | 6.0 tok/s |

**The 399.2 tok/s result used just 300 input tokens per request.** With an actual 323K prompt, generation after prefill still ran at about 93 tok/s, but the user waited nearly 80 seconds for the first text. Including prefill brought the average down to 6.0 tok/s.

Follow-up questions have different economics. In a separate chat experiment, I kept the document fixed and changed only the final question. The server reused 329,782 tokens and processed just 1,029 again. Time to first text fell from 66.65 to 0.46 seconds. Editing the beginning of the document dropped reuse to zero and pushed the wait back to about 66 seconds. Three 60K documents showed a similar pattern, with median time to first text falling from 9.54 to 0.27 seconds.

On a harder task that required combining values across turns, cached and fully recomputed requests both scored 0/4. Reusing a prefix saved the cost of reading it again. Reasoning across turns still needs a separate test.

[Shared capacity measurements](data/capacity.json) · [Changed questions, document edits, and extra turns](data/cache.csv)

## 6. What I would try first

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
