# 单卡 L40 推理和算子实验

**中文** · [English](README.en.md) · [完整报告](../REPORT.md) · [主复现指南](../REPRODUCE.md)

本目录提供两组独立的服务测试和一组单层实验。记录包括黎曼 IQ3 的 MTP 步数、微批量和 IQ3_S 权重重排对照，以及 Qwen4 辅助表的 Triton 查表算子。

## 1. 离线核验

请保留完整仓库结构，在仓库根目录运行 `cd lab`。以下命令均在此目录执行。用 Python 3.10+ 运行 `python verify_results.py`。离线核验只依赖标准库。程序按每轮输出总量和整轮墙钟时间复算吞吐，合并同组请求后按最近秩法计算首字 p50 和 p95，检查输入哈希、输出长度异常计数、答题分数与算子计时。

- [跨部署 MTP 对照](../data/controls.json)使用 `cases.json.gz` 中的 300 输入和 [inputs.json.gz](../data/inputs.json.gz) 中的 512、4096、32768 输入。与预测深度实验分开统计。
- `evidence.json` 的第一项是实测批次，第二项存放启动参数、后端和权重标识、逐题评分与回答哈希、Nsight 汇总和辅助表测试。
- `timings` 每行依次为请求编号、相对开始秒数、首字秒数、TPOT 毫秒数、答完秒数。
- `cases.json.gz` 保存三组实际回放的合成 token ID 以及 110 道严格 JSON 题。质量测试允许正常结束，独立于定长性能测试。相同总分可能对应不同题目。

## 2. 复测 llama.cpp

测试使用一张 NVIDIA L40、llama.cpp b13084、GSQ-RCO IQ3_XXS 主分片和它的 Q8_0 辅助表。把环境变量 `SERVER`、`MODEL`、`NGRAM` 分别指向自己的 llama-server、GGUF 主分片和辅助表。每组单独启动服务。示例使用微批量 512 和 MTP-3。

```bash
"$SERVER" -m "$MODEL" --ple "$NGRAM" -ngl 99 -c 331776 --parallel 8 --kv-unified \
  -ctk q8_0 -ctv q8_0 -fa on -b 2048 -ub 512 -t 24 -tb 24 --jinja \
  --reasoning-effort off --host 127.0.0.1 --port 8027 --metrics --cache-ram 0 \
  --no-cache-idle-slots --slot-prompt-similarity 0 --no-context-shift \
  --spec-type draft-mtp --spec-draft-n-max 3
```

- MTP 实验把最后一行依次替换成 `--spec-type none` 或 `--spec-type draft-mtp --spec-draft-n-max N`，N 取 1、2、3。实测启动顺序为 2、关闭、3、1。另开终端执行 `python replay.py short --output short.jsonl`，再执行 `python replay.py json --output quality.json`。每次选择新的输出文件名。
- 长输入实验关闭 MTP。微批量 `-ub` 依次取 512、1024、2048、4096，`-b` 取 2048 与微批量的较大值。使用 `python replay.py screen --output screen.jsonl` 做 4K 筛选。1024 和 2048 中更快的一组同时测试重排库。重排代码及编译步骤见[项目复现说明](../REPRODUCE.md)，选择 full，服务进程设置 `L40_PAIR_GSQ=1`。原版保持未设置或 0。
- 完整验证用 `python replay.py long --output long.jsonl`。该命令先跑三轮 4K，再跑三轮 40K，不要与 screen 在同一服务上重复执行。基线在筛选前运行，筛选最快的 4096 和显存较省的 2048 分别另起服务复测。`stock512`、`budget2048`、`verify_stock4096` 分别对应报告中三行。长文测试结束后另跑 `python replay.py json --output check.json` 评估短题。每轮 8 条，均并发 8，首轮 4K 前用 8 条各输出 64 个 tokens 的请求预热。预热不计时。短请求则每轮预热，32 条按并发 8 循环补位。
- 回放脚本复用同一批输入和服务计数器，是精简的复现工具。原始压测还采集 GPU 统计、服务日志和流式 UTF-8 完整性信息。显存为服务采样峰值，包含 KV 缓存和引擎开销。性能数字仅适用于本机配置和受控合成负载。

## 3. 四种部署的 MTP 对照

GGUF 配置见第 2 节。Unsloth IQ3 和 Q4 使用各自的主分片和对应 IQ4_NL 辅助表。关闭和开启 MTP-3 各启动一次。FP8 按[主指南第 4 节](../REPRODUCE.md)启动，调度预算改为 8192，开启时保留 `--speculative-config`，关闭时去掉整个参数。每组预热后测三轮。对照数据中 `.300`、`.512` 等后缀表示每条实际输入数。

回到仓库根目录，在对应服务运行时执行下列命令。前一条用于 llama.cpp，后两条用于 vLLM。每个负载命令执行三次。`--warmup-batch` 使用 8 条各输出 64 个 tokens 的预热请求。计时只覆盖后面的正式请求。

```bash
python -m tools.replay --length 300 --output 300 --concurrency 8 --count 32 --warmup-batch
python -m tools.replay --url http://127.0.0.1:8017 --model qwen --length 300 --output 300 --concurrency 8 --count 32 --warmup-batch
for length in 512 4096 32768; do
  count=16
  if [ "$length" = 32768 ]; then count=8; fi
  python -m tools.replay --url http://127.0.0.1:8017 --model qwen --length "$length" \
    --output 512 --concurrency 8 --count "$count" --warmup-batch
done
```

以上脚本复现负载和计时，不会自动记录显存或服务计数器。开关对照和预测深度实验各有独立基线。下节仍在 `lab` 目录执行。

## 4. vLLM 层级验证

`packed_ple.py` 提供仅用于单卡推理的 GGUF PLE 模块。它从主文件读取哈希参数，把独立的 `per_layer_token_embd.weight` 加载为紧凑字节表。Triton 将随机行读取、解包、反量化合并为一次操作。使用 64 位地址计算，处理超过 4 GiB 的表。依赖 llama.cpp b13084 附带的 gguf-py 以及带 `vllm.models.qwen4_exp.nvidia.ngram_embedding` 的 vLLM。具体包版本见实测 JSON。

从干净的终端在空闲单卡上执行。`LL` 指向 llama.cpp b13084 源码目录。第二行使用小型合成表，仅测试层接口。第三行实际加载整张表，注意为模型表和计算工作区预留显存。

```bash
export PYTHONPATH="$LL/gguf-py:$PYTHONPATH"
python bench_ple.py --smoke
python bench_ple.py --model "$MODEL" --table "$NGRAM" --output ple.json
```

Unsloth 可把 `NGRAM` 指向匹配的 IQ4_NL 第二分片，`MODEL` 指向第一分片。`--sha256` 可校验整个辅助文件的 SHA-256。

基准复用已安装 vLLM 的 `compute_ngram_ids` 和 `forward`，跳过分布式 HF 初始化，替换内层查表。CPU 与 GPU 的行号逐项比对，输出和 gguf-py 独立解码的 BF16 结果逐项比对。性能部分使用同样的紧凑权重、行号和解码公式，比较先 index_select 再解码与融合查表。16 组输入通过 CUDA Graph 重放，预热后按正反顺序切换，收集 16 对样本。每次只计查表及解码，不包括计算行号、载入和模型前向的其他部分。短负载可能命中 GPU 缓存。

这是一个单层实验。尚未接入完整 GGUF 主干的专家权重、合并投影、MTP 和完整服务加载流程。这些微秒数不能直接换算成整机吞吐增幅。
