# Qwen4 on L40

单张 NVIDIA L40 上的 Qwen4-35B-A3B 推理优化实验。代码涵盖 llama.cpp 的 IQ3_S 权重加载、vLLM 的 Triton 投影插件、长短请求调度和流式压测。

**[阅读完整报告](REPORT.md)**　·　[复现实验](REPRODUCE.md)　·　[查看测量数据](data/)

| 问题 | 实现 | 在同一负载下测到的变化 |
|---|---|---|
| 能否少做一次重复的权重解码？ | [CUDA 分块加载](cuda/pair4.cuh) 与 [条件分派](cuda/dispatch.cuh) | 主力 IQ3_S 内核耗时 −26.8%。4K 输入、32 输出、单请求首字 608 → 574 ms，显存 +8.37 GiB |
| 一次应该让多少输入进入引擎？ | [固定负载回放](tools/replay.py) 与 vLLM 预算对照 | FP8，512 输入、512 输出、并发 8，总吞吐 490 → 598 tok/s。32K 输入的逐词间隔变长 |
| 长文插入时怎样保护短问答？ | [入口队列](serving/admission.py) 与 [自动切换](serving/switching.py) | 16 短、4 长混跑三轮，短请求按时完成 11/48 → 48/48。长请求完成 p95 增加 2.75 秒 |

![不同负载下首字耗时的三轮配对变化](figures/ttft.svg)

## 无需 GPU 即可复算

使用 Python 3.10 或更高版本，在仓库根目录运行以下命令。复算和测试仅依赖标准库。

```bash
python -m tools.analyze
python -m unittest discover -s tests -v
```

公开记录包含 2,193 条固定负载请求、480 条混合请求、逐题判分、算子输出摘要与 Nsight 内核统计。合成输入可直接回放。模型权重、环境、原始回答和二进制轨迹单独保管。

## 代码入口

- [cuda/](cuda/) 实现运行时重排，按指定 llama.cpp 构建生成两种独立 CUDA 库，并对比真实 GGUF 权重下的矩阵输出。
- [projection/](projection/) 提供按形状启用的 BF16 小批量投影插件。整机效果随负载变化，默认关闭。
- [serving/](serving/) 包含单长文限流、短请求保护和按到达间隔切换的调度实现。
- [tools/](tools/) 提供固定长度与混合流量回放，以及公开数据的统计复算。
- [tests/](tests/) 检查排队行为、超时、流式计数、数据完整性与主要结论。

本仓库记录局部工程改动。Qwen 模型、GSQ-RCO 和 Unsloth 量化、llama.cpp 矩阵乘主体、vLLM 调度器及 MTP 实现来自各自上游。
