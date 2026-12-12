# Qwen4 inference on a single NVIDIA L40

[中文](README.md) · **English**　|　[Full report](REPORT.en.md) · [Reproduce the experiments](REPRODUCE.en.md) · [Measurements](data/)

Where does the time go while a user waits for an answer? I ran Qwen4-35B-A3B on one L40 and tested three changes independently. I rewrote a CUDA weight loader in llama.cpp, tuned the token budget in vLLM, and built a queue that controls when long prompts enter the engine.

## How one reply finished four seconds earlier

During a mixed workload, one short request produced its first text in 1.76 seconds but took 6.35 seconds to finish. When the queue gave active short requests time to finish before admitting more long prompts, the **entire reply arrived in 1.84 seconds**.

![Time to first text and completion for the same short request under two policies](figures/timeline.en.svg)

The chart follows the 14th short request in the second run. Across all three runs, **11 of 48** short requests met both targets under the one-long-request limit. With short-request priority, **48 of 48** did. The targets were two seconds to first text and five seconds to finish. Long requests paid for the improvement. Their p95 completion time rose from 15.11 to 17.86 seconds. [Queue implementation](serving/admission.py) · [All requests](data/traffic.csv)

## Two other findings

**CUDA weight loading.** IQ3_S has only 16 possible signed values before scaling. I used that property to move repeated decoding to the first use of each weight tensor. Nsight measured a **26.8% reduction** in mean time for the target kernel. On a warm server with a single 4K-token prompt and 32 output tokens, time to first text fell from 608 to 574 ms at a cost of 8.37 GiB of extra GPU memory. [CUDA loader](cuda/pair4.cuh) · [Dispatch and fallback](cuda/dispatch.cuh)

**FP8 scheduling.** Cutting the vLLM token budget per step from 8,192 to 4,096 raised aggregate throughput from 490 to **598 output tokens/s** with eight concurrent requests, each with 512 tokens in and 512 out. With 32K-token prompts, time per output token rose by about 47%. The [report](REPORT.en.md) covers where each setting helps and why I left the [Triton projection plugin](projection/plugin.py) off by default.

## Check the numbers locally

Python 3.10+ and the standard library are enough to recompute the metrics and run the timing, queue, and data checks.

```bash
python -m tools.analyze
python -m unittest discover -s tests -v
```

The repository includes 2,193 fixed-workload request timings, 480 mixed-traffic records, per-item scores, Nsight kernel statistics, and synthetic token inputs for replay. For a GPU run, supply the weights and matching engine builds described in the [reproduction guide](REPRODUCE.en.md).

The model, GSQ-RCO and Unsloth quantization, engine implementations, and MTP come from upstream projects. My changes cover weight loading, the projection plugin, request admission, and measurement.
