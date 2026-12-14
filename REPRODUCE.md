# 实验复现指南

**中文** · [English](REPRODUCE.en.md)　｜　[阅读报告](REPORT.md) · [仓库首页](README.md)

## 1. 复算公开记录

使用 Python 3.10+ 执行 `python -m tools.analyze`、`python lab/verify_results.py` 和 `python -m unittest discover -s tests -v`。无需安装推理引擎。运行 `python -m tools.figure` 可以从实测数据重新生成中英文图表。下表说明每份数据可以核查的结论。

| 文件 | 数据含义 |
|---|---|
| [batches.csv](data/batches.csv) · [latency.csv](data/latency.csv) | 前六列构成批次键，单次计时包含整个批次的 wall_s。latency 中的 index 对应输入序号。时间单位秒。deployment 显存为采样观察值，paired 和 selective 为预热后占用 |
| [inputs.json.gz](data/inputs.json.gz) | 生成性能数据的合成 token ID，按长度和混合流量分组。单请求取同组前若干条。256 输入取 512 的前缀 |
| [micro.csv](data/micro.csv) · [profiles.json](data/profiles.json) | 独立微基准每次测量的中位耗时、寄存器和输出 SHA256，以及 Nsight 选中的 IQ3_S 统计行和原始轨迹 SHA256 |
| [startup.json](data/startup.json) | 每次独立启动后第一条 1024 输入、12 输出预热请求的首字时间，单位 ms |
| [quality.csv](data/quality.csv) | 每题是否通过、答案 SHA256。deployment 的题集只执行一次。serial、concurrent 分别对应 CUDA 串行和并发验收 |
| [traffic.csv](data/traffic.csv) | 实际到达、入口等待、端到端指标。wall_s 在同批次各行重复，计算吞吐只使用一次。固定长度续写的 correct 留空 |
| [cache.csv](data/cache.csv) · [capacity.json](data/capacity.json) | 同文换问题、追加对话、修改文档前部的配对结果，以及独立的 324K 共享池测试 |
| [projection.csv](data/projection.csv) · [projection_service.csv](data/projection_service.csv) | Triton 形状筛选与整机三轮数据，policy 和 kernel 只差插件开关 |
| [controls.json](data/controls.json) | 14 组 MTP 开关对照，按配置与输入长度分组。包含 42 轮的逐请求计时、输入 SHA-256 与引擎计数器 |
| [实验记录](lab/evidence.json) · [输入](lab/cases.json.gz) · [实验指南](#lab) | 黎曼 IQ3 的预测深度、微批量、权重重排、逐题结果、Nsight 汇总与两种 Triton 查表计时 |

**可复核范围。** 用统计记录可以重算性能、统计判分、核对哈希是否相等。单靠哈希不能还原输出矩阵或重判答案。原始 GGUF、检查点、长文题、第三方题目、服务日志和二进制轨迹未随仓库分发。GPU 重跑需要自行准备模型、引擎及相应的上游依赖。

### 权重来源与文件核验

四种部署来自三个公开量化仓库。2026 年 12 月 13 日按文件名与完整 SHA-256 比对，33 个 FP8 分片和 6 个 GGUF 文件均与公开文件相符。下表列出核验时的仓库参考提交。实验下载时没有保存原始检出记录，同一份权重可能出现在多个提交中。复现时以[模型清单](data/model_manifest.json)中的文件哈希为准。

| 部署 | 公开仓库 | 复现参考提交 | 已匹配文件 |
| --- | --- | --- | ---: |
| Qwen · FP8 | [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | [`96ea0a8503ca`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/commit/96ea0a8503cae69ab63ba4710bce595e50d2998e) | 33 |
| ISTA-DASLab · GSQ-RCO IQ3 | [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | [`5ad37d0645bf`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/commit/5ad37d0645bfce69cab202c1077fad1243e25bed) | 2 |
| Unsloth · IQ3 / Q4 | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | [`3260a77d6f04`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/commit/3260a77d6f04ad2a5b227b1915b6a1d148140fad) | 4 |

**本地核验**　在仓库根目录执行下列命令。四个变量分别指向本机相应权重目录，两个 Unsloth 方案可以共用一个快照目录。脚本按清单中的相对路径查找文件，也支持把所需文件放在同一层目录。脚本逐个检查文件长度和完整 SHA-256，缺失或不匹配时返回非零退出码。只需执行所用部署对应的命令。

```bash
python -m tools.verify_weights fp8 "$FP8_DIR"
python -m tools.verify_weights gsq_iq3 "$GSQ_DIR"
python -m tools.verify_weights ud_iq3 "$UD_IQ3_DIR"
python -m tools.verify_weights ud_q4 "$UD_Q4_DIR"
```

GGUF 全文件哈希来自原始实验。FP8 实验当时记录了文件大小、修改时间和文件头哈希。2026 年 12 月 12 日计算完整分片哈希时，这三项均与实验记录相符。上述 39 个文件仅涵盖权重。配置、分词器和 llama-server 的校验值单列在清单中。vLLM 构建为 `0.35.0rc1.dev707+g198327ec5`。

### 参数与量化名称

| 简称 | 含义 |
| --- | --- |
| 黎曼 IQ3 | GSQ-RCO IQ3_XXS 是文件方案名。专家权重采用混合编码，其中 66 个张量为 IQ3_S。辅助表为 Q8_0 |
| Unsloth IQ3 / Q4 | UD-IQ3_XXS 与 UD-Q4_K_M 的第一分片分别提供主权重。第二分片为 IQ4_NL 辅助表，二者哈希相同 |
| FP8 | vLLM 部署。NVFP4 指 KV 缓存格式 |
| MTP-3 | 每步最多提出 3 个候选 token，实际接受数由验证决定 |
| 批量 / 微批量 | llama.cpp 的 `-b` 设逻辑批量，`-ub` 限制物理批量 |
| 调度预算 | vLLM 的 `max_num_batched_tokens`，每步可调度的 token 总数 |
| 固定槽 / 共享池 | 原始和 CUDA 对照为 `-c 524288 --parallel 8 --no-kv-unified`。容量、深度和 40K 对照为 `-c 331776 --parallel 8 --kv-unified` |

原始部署的 110 个 JSON 提示和标准答案已与 [lab 题集](lab/cases.json.gz)逐题核对，顺序一致。`quality.csv` 中的 `pass` 是严格判分，`strip_fences_pass` 单列去围栏结果。不同服务启动后分别测试的 85/110 和 86/110 不构成单变量对照。

<a id="cuda-build"></a>

## 2. 构建和检查 CUDA 分支

目标为单张 SM89 L40、Linux、NVCC 13.0.88、[llama.cpp](https://github.com/ggml-org/llama.cpp) b13084 的 CUDA 共享库构建。需要完整上游源树与编译对象。生成器使用 CMake Unix Makefiles 的 compile_commands.json 和 link.txt，校验四个上游文件的哈希。若不匹配，应核对源代码和 ABI。请在相同 CUDA 工具链中执行，确保 nvcc、共享库与 gguf-py 的 Python 依赖可用。

```bash
# 将 LL、MODEL、NGRAM 分别设为源码目录、GSQ-RCO IQ3_XXS 首分片和对应 Q8_0 辅助表路径
cmake -S "$LL" -B "$LL/build" -G "Unix Makefiles" \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DBUILD_SHARED_LIBS=ON \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build "$LL/build" --target llama-server -j 8
export LD_LIBRARY_PATH="$LL/build/bin:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$LL/gguf-py:${PYTHONPATH:-}"
python cuda/build.py "$LL" "$LL/build"
python cuda/compare.py "$MODEL" > runs-micro.csv
```

构建默认写入新的 build 目录。重复构建请传入不同的 `--output`，并把对应目录传给 compare.py 的 `--build`。reference 和 packed 是微基准，full 和 gate 是私有后端。只在目标进程选择私有库，原始安装库保持原样。

compare.py 从 GGUF 表读取第 0 层下投影和第 7 层门控矩阵偏移。两种路由、种子 1031 和 1139、输入 256/512/1024、六种分块宽度合计 144 对。两组输入均从相同权重开始，按种子交替执行顺序。每对写出临时 FP32 矩阵并逐字节比较。

## 3. 启动黎曼 IQ3 并回放

以下函数在当前 shell 前台运行一个服务。每次只启动一个，服务就绪后从另一个终端执行压测。使用本机地址，避免公开未经认证的推理服务。

```bash
serve_iq3() {
  "$LL/build/bin/llama-server" -m "$MODEL" --ple "$NGRAM" \
    -ngl 99 -c 524288 --parallel 8 --no-kv-unified -ctk q8_0 -ctv q8_0 \
    -fa on -b 2048 -ub "${UBATCH:-1024}" -t 24 -tb 24 --jinja \
    --reasoning-effort off --host 127.0.0.1 --port 8027 --metrics \
    --cache-ram 0 --no-cache-idle-slots --slot-prompt-similarity 0 \
    --no-context-shift --spec-type none
}
# 原始安装库
serve_iq3
# 停止上一个服务后，分别执行以下两条中的一条
LD_LIBRARY_PATH="$PWD/build/full:$LD_LIBRARY_PATH" L40_PAIR_GSQ=1 serve_iq3
LD_LIBRARY_PATH="$PWD/build/gate:$LD_LIBRARY_PATH" L40_PAIR_GSQ=1 serve_iq3
```

用日志中的 `L40_PAIR pack` 和 `L40_PAIR launch` 检查真实命中。参考配置分别命中 0、63 和 34 个张量。若没有命中，请检查实际加载的动态库、上游构建、模型类型和剩余显存。只适用于单进程内不可变的权重。图捕获时不新增副本，分配时预留 3 GiB，最多缓存 66 个张量。重启原版服务即可恢复。

```bash
python -m tools.replay --length 4096 --output 32 --concurrency 1 --count 8
python -m tools.replay --length 4096 --output 128 --concurrency 8 --count 8
```

脚本可加 `--save runs/case.json` 保存本次结果。为方便独立使用，回放器默认先做一次预热。复测正式协议时，服务启动后先以 1024、512、256、4096 长度各预热一次，每次输出 12。单请求批次另用一条输出 8 的请求预热。已完成预热时可用 `--skip-warmup`。请求数和输入输出长度按批次表设置，进程启动次序如下。

- **paired** 按 stock / pair、pair / stock、stock / pair 的顺序。stock 对应安装库，pair 对应 full。
- **selective** 按 stock / pair / pairgate 开始，每轮向左轮换一位。pairgate 对应 gate。
- **deployment** 使用安装库。gsq_iq3 将微批量设为 512，gsq_iq3_batch 设为 1024，gsq_iq3_mtp 在 1024 上将 `--spec-type none` 改为 `--spec-type draft-mtp --spec-draft-n-max 3`。ud_iq3 和 ud_q4 使用相应的 Unsloth GGUF 和 IQ4_NL 辅助表，微批量 512。后缀 _q8 代表仅更换辅助表的对照。

Nsight 单独采集。用 full 库分别设 `L40_PAIR_GSQ=0` 和 `1`，在服务预热后对一批 4096 输入、128 输出、并发 8 的请求开启 CUDA Graph 节点采集。按 `cuda_gpu_kern_sum` 中的量化类型 21、分块列数及调用数对齐，区分 `mul_mat_q` 和 `l40_pair_mmq`。正式吞吐测量关闭分析器。

<a id="vllm"></a>

## 4. vLLM 和混合流量

实验使用 [vLLM](https://github.com/vllm-project/vllm) 0.35.0rc1.dev707 以及匹配的 Qwen4 FP8 模型、配置与分词器。复现前确认本地构建支持该模型和下列选项。原机有适配模型的环境，仓库没有封装整个引擎安装过程。

```bash
vllm serve "$FP8" --host 127.0.0.1 --port 8017 --served-model-name qwen \
  --max-model-len 65536 --max-num-seqs 8 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.95 --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 --no-enable-prefix-caching \
  --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
  --generation-config vllm --language-model-only
```

原实验允许执行已审核的本地模型代码。如环境需要 `--trust-remote-code`，请先审阅实际代码。fp8_base 的预算为 8192，fp8_policy 为 4096。两者保留原有 MTP-3 与 NVFP4 KV。引擎就绪后使用以下命令。

```bash
python -m tools.replay --url http://127.0.0.1:8017 --model qwen \
  --length 512 --output 512 --count 16 --concurrency 8
python -m tools.replay --url http://127.0.0.1:8017 --model qwen --mixed guarded
```

`--mixed` 覆盖固定批次参数，按 16 短、4 长的时间表投放请求，每条输出 128。对照模式为 direct、one_long、guarded，按此顺序开始，每轮轮换。auto 额外用于按到达间隔切换的探索。自然结束聊天使用独立题集，公开数据可重算时限与判分，回放器只生成固定长度请求。

## 5. 可选投影插件

在匹配的 vLLM、PyTorch 和 Triton 环境中执行 `python -m pip install --no-deps ./projection`。通过 vLLM general_plugins 入口注册。只在测试进程设置 `L40_ENABLE_SKINNY=1`，默认使用包内的 [plans.json](projection/plans.json)。从服务日志检查 `L40_SKINNY` 安装记录。模型内部模块路径依赖所测构建，其他版本需要核实接口。取消该环境变量并重启服务即可关闭。

数据中的 profile、deployment、paired、selective 和流量测试各有独立基线。公开代码整理了构建路径、参数入口和异常处理，历史计时采用报告中的正式实验。代码整理后的真实服务试跑只检查库加载和请求完整性。

<a id="lab"></a>

## 6. MTP、324K 共享池和查表算子

以下命令均在仓库根目录执行。各配置的吞吐增幅按三轮中位数之比计算。[离线核验脚本](lab/verify_results.py)从批次总耗时与输出量复算吞吐，合并同组请求后取最近秩 p50 和 p95，并核对输入哈希、输出长度、判分和算子计时。

- [跨部署 MTP 对照](data/controls.json)使用 [lab/cases.json.gz](lab/cases.json.gz) 中的 300 输入和 [inputs.json.gz](data/inputs.json.gz) 中的 512、4096、32768 输入。与预测深度实验分开统计。
- [lab/evidence.json](lab/evidence.json) 的第一项是实测批次，第二项存放启动参数、后端和权重标识、逐题评分与回答哈希、Nsight 汇总和辅助表测试。
- `timings` 每行依次为请求编号、相对开始秒数、首字秒数、TPOT 毫秒数、答完秒数。
- [lab/cases.json.gz](lab/cases.json.gz) 保存三组实际回放的合成 token ID 以及 110 道严格 JSON 题。质量测试允许正常结束，独立于定长性能测试。相同总分可能对应不同题目。

<a id="lab-replay"></a>

### 6.1 黎曼 IQ3 预测深度与微批量实验

测试使用一张 NVIDIA L40、llama.cpp b13084、GSQ-RCO IQ3_XXS 主分片和它的 Q8_0 辅助表。把环境变量 `SERVER`、`MODEL`、`NGRAM` 分别指向自己的 llama-server、GGUF 主分片和辅助表。每组单独启动服务。示例使用微批量 512 和 MTP-3。

```bash
"$SERVER" -m "$MODEL" --ple "$NGRAM" -ngl 99 -c 331776 --parallel 8 --kv-unified \
  -ctk q8_0 -ctv q8_0 -fa on -b 2048 -ub 512 -t 24 -tb 24 --jinja \
  --reasoning-effort off --host 127.0.0.1 --port 8027 --metrics --cache-ram 0 \
  --no-cache-idle-slots --slot-prompt-similarity 0 --no-context-shift \
  --spec-type draft-mtp --spec-draft-n-max 3
```

- MTP 实验把最后一行依次替换成 `--spec-type none` 或 `--spec-type draft-mtp --spec-draft-n-max N`，N 取 1、2、3。实测启动顺序为 2、关闭、3、1。另开终端，在仓库根目录执行 `python lab/replay.py short --output short.jsonl`，再执行 `python lab/replay.py json --output quality.json`。每次选择新的输出文件名。
- 长输入实验关闭 MTP。微批量 `-ub` 依次取 512、1024、2048、4096，`-b` 取 2048 与微批量的较大值。使用 `python lab/replay.py screen --output screen.jsonl` 做 4K 筛选。1024 和 2048 中更快的一组同时测试重排库。重排代码及编译步骤见[第 2 节](#cuda-build)，选择 full，服务进程设置 `L40_PAIR_GSQ=1`。原版保持未设置或 0。
- 完整验证用 `python lab/replay.py long --output long.jsonl`。该命令先跑三轮 4K，再跑三轮 40K，不要与 screen 在同一服务上重复执行。基线在筛选前运行，筛选最快的 4096 和显存较省的 2048 分别另起服务复测。`stock512`、`budget2048`、`verify_stock4096` 分别对应报告中三行。长文测试结束后另跑 `python lab/replay.py json --output check.json` 评估短题。每轮 8 条，均并发 8，首轮 4K 前用 8 条各输出 64 个 tokens 的请求预热。预热不计时。短请求则每轮预热，32 条按并发 8 循环补位。
- 回放脚本复用同一批输入和服务计数器，是精简的复现工具。原始压测还采集 GPU 统计、服务日志和流式 UTF-8 完整性信息。显存为服务采样峰值，包含 KV 缓存和引擎开销。性能数字仅适用于本机配置和受控合成负载。

<a id="mtp-controls"></a>

### 6.2 四套部署的 MTP 开关对照

GGUF 启动命令见[第 6.1 节](#lab-replay)。Unsloth IQ3 和 Q4 使用各自的主分片和对应 IQ4_NL 辅助表。关闭和开启 MTP-3 各启动一次。FP8 按[第 4 节](#vllm)启动，调度预算改为 8192，开启时保留 `--speculative-config`，关闭时去掉整个参数。每组预热后测三轮。对照数据中 `.300`、`.512` 等后缀表示每条实际输入数。

在对应服务运行时执行下列命令。前一条用于 llama.cpp，后两条用于 vLLM。每个负载命令执行三次。`--warmup-batch` 使用 8 条各输出 64 个 tokens 的预热请求。计时只覆盖后面的正式请求。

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

以上脚本复现负载和计时，不会自动记录显存或服务计数器。开关对照和预测深度实验各有独立基线。

<a id="lookup"></a>

### 6.3 vLLM 单层 Triton 查表验证

[lab/packed_ple.py](lab/packed_ple.py) 提供仅用于单卡推理的 GGUF PLE 模块。它从主文件读取哈希参数，把独立的 `per_layer_token_embd.weight` 加载为紧凑字节表。Triton 将随机行读取、解包、反量化合并为一次操作。使用 64 位地址计算，处理超过 4 GiB 的表。依赖 llama.cpp b13084 附带的 gguf-py 以及带 `vllm.models.qwen4_exp.nvidia.ngram_embedding` 的 vLLM。具体包版本见[实验记录](lab/evidence.json)。

从干净的终端在空闲单卡上执行。`LL` 指向 llama.cpp b13084 源码目录。第二行使用小型合成表，仅测试层接口。第三行实际加载整张表，注意为模型表和计算工作区预留显存。

```bash
export PYTHONPATH="$LL/gguf-py:$PYTHONPATH"
python lab/bench_ple.py --smoke
python lab/bench_ple.py --model "$MODEL" --table "$NGRAM" --output ple.json
```

Unsloth 可把 `NGRAM` 指向匹配的 IQ4_NL 第二分片，`MODEL` 指向第一分片。`--sha256` 可校验整个辅助文件的 SHA-256。

基准复用已安装 vLLM 的 `compute_ngram_ids` 和 `forward`，跳过分布式 HF 初始化，替换内层查表。CPU 与 GPU 的行号逐项比对，输出和 gguf-py 独立解码的 BF16 结果逐项比对。性能部分使用同样的紧凑权重、行号和解码公式，比较先 index_select 再解码与融合查表。16 组输入通过 CUDA Graph 重放，预热后按正反顺序切换，收集 16 对样本。每次只计查表及解码，不包括计算行号、载入和模型前向的其他部分。短负载可能命中 GPU 缓存。
