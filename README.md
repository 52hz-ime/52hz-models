# 52Hz Models

52Hz 的模型适配、训练、转换和推理实验。

## 计划内容

- 本地模型和远程模型 Provider
- Prompt 与结构化输出模板
- 拼音、混输和噪声输入数据处理
- LoRA 或其他微调实验
- 模型量化和导出
- CPU、GPU 和端侧推理基准
- 模型能力和运行时元数据

模型权重不直接提交到 Git。仓库只保存配置、脚本、评测结果和可复现实验记录。

## 本地推理

本次 Qwen 2B / 27B 选型实验的命令、用例和评分器都在本仓库。在本仓库根目录运行 `make help` 查看入口。完整流程需要 Linux、GNU Make、Bash、Python 3.8+、[uv](https://docs.astral.sh/uv/)、Docker（已配置 NVIDIA 容器运行时）、`curl`、`jq`、`flock` 和 `sha256sum`。唯一的 Python 依赖是 `pypinyin`（用来把回复反译成拼音，做输出校验和容忍层评分），由 `uv.lock` 锁定；所有 Python 命令通过 `uv run python` 运行，第一次会自动创建 `.venv`。`prepare` 下载的是推理镜像和模型，不安装 Docker 或显卡驱动。

```sh
make prepare MODEL=2b
make serve MODEL=2b
make status                # 就绪后再运行下一条；未就绪可用 make logs 看加载进度
make eval
make stop
```

`WORKERS`（默认 4）是同时在途的请求数：`serve` 按它开服务端槽位，每个槽位 4096 上下文；`infer`、`eval`、`benchmark` 按它开线程。两边要一致。27B 开 4 个槽位在 24 GB 显卡上占约 17.8 GB。**对比两个版本时用 `WORKERS=1`**：串行时同一批请求的结果逐次相同；4 并发下批处理会改变浮点结果，两次运行之间约有 3%–10% 的回复不同（40 条里 1–2 条，另一次 180 条里有 18 条），几个百分点的差异分不清是改进还是噪声。

`prepare` 不启动容器，可在能联网时单独运行。它复用已有镜像，把所选 GGUF 下载到 `~/.cache/52hz/models`（可用 `MODEL_DIR` 覆盖）；2B 权重约 1.2 GiB，27B 约 15.4 GiB，镜像另计。未完成的下载保留为 `.part`，重跑时续传；下载完成并校验 SHA-256 后才更名。`serve` 会先执行 `prepare`，无需手动重复准备，再从本地文件后台启动模型。`stop` 保留镜像和权重。

切换 27B 时先停 2B，再运行 `make serve MODEL=27b`。`make eval` 评测当前服务，不会自动换模型。需要区分两组结果时，可分别指定 `RUNS_DIR=runs/2b`、`RUNS_DIR=runs/27b`。服务只监听本机端口；使用非默认端口时为 `serve`、`status`、`smoke`、`infer` 和 `eval` 指定相同的 `PORT`（默认 8089）。

## Web 输入实验台

先启动本地模型（若已启动无需重启），另一个终端运行 `make web`，打开 **http://127.0.0.1:8090**。首次构建需要 Node.js 22.12+ 和 npm；不需要 Vercel 账号或 API key。`WEB_PORT` 设置页面端口，`PORT` 指向模型服务。Ctrl+C 只关闭网页服务，不停止模型。

在「原始按键」输入拼音，或用场景旁的载入按钮填入示例（切换或重新载入场景会清空输入区）。默认停止输入 400 ms 后异步预览，空格可结束输入；关闭实时预览可以对比只在结束时调用的延迟。用鼠标或键盘选中一段原始按键，按 F2 或点击 More 展开局部选项，没选中片段时使用整段。每次选择后把已选译文带入整句重评。由 More 发起的选择只回到编辑；由空格发起的选择在歧义消除时提交。组合态为空时可撤销最近一次上屏。原始按键内需要字面空格时使用 Shift+Space。

**首尾标点按原样保留，不做全半角转换。** 单独输入 `……` 或句首输入 `「` 直接上屏，不调用模型。输入 `nihao！` 时，`！` 立即可见，只把 `nihao` 送去解码；若需选词，选完正文再一起上屏，期间可继续输入下一段。`。！？`、`!?`、逗号和右括号等可以结束本段；可能出现在正文内部的 `.`、`-`、`'` 等不抢先断句，留到空格确认，因此 `3.14`、`PR-239` 和 `xi'an` 仍可连续输入。

页面显示当前模型、可编辑的上下文和逐行记忆；已提交文本也会加入后续请求的上下文。调用记录可展开查看请求、响应和端到端耗时（包括等待前一请求的时间，不含输入防抖），保留最近 50 次已发出的调用。页面采用 Vercel AI SDK UI 的 `useObject` 对完整 JSON 做结构校验；本地 Python 服务复用批量评测的 `infer.predict`，不按 token 提前上屏。同一页面只允许一个模型调用在途，后续只保留最新待发请求；旧结果标记为过期。输入和日志只保存在当前页面内存中，不写入 `runs/`。

浏览器回归：先 `make web-build`，首次测试时在 `web` 目录运行 `npx playwright install chromium`，再从仓库根目录运行 `make web-test`。用例会启动临时 Web 端口、模拟模型响应，不需要 GPU。

## Structure V2 阶段一实验

从仓库根目录运行。纯覆盖模式在本地检查目标全文能否通过输入图。

~~~bash
uv run python experiments/v2_probe.py runs/iter-07/coverage --coverage-only
~~~

完整回归使用单槽位 llama.cpp 服务和同一份 GGUF。当前词表读取器支持 GPT-2 字节编码。下面使用的语料词表是含 word 和 count 的 JSONL。每次运行选择新的输出目录。

~~~bash
make serve MODEL=27b WORKERS=1 PORT=8092   # 已经启动时跳过
GGUF=~/.cache/52hz/models/Qwen3.8-27B-UD-Q4_K_M.gguf
LEXICON=/data/52hz-eval/build/benchmark/lexicon.jsonl
uv run python experiments/v2_probe.py runs/iter-07/main \
  --gguf "$GGUF" --lexicon "$LEXICON" --beam 3 --top-k 2048 \
  --max-calls 256 --max-steps 768 --evaluate
uv run python experiments/v2_probe.py runs/iter-07/open \
  --dataset tests/fixtures/v2_open --gguf "$GGUF" --lexicon "$LEXICON" \
  --beam 4 --top-k 2048 --max-calls 256 --max-steps 768 --evaluate
~~~

默认主集包含 17 条基础用例、20 条输入。012 超出纠错范围，017–019 单列。可追加 `--ids algorithm-009 algorithm-011 algorithm-013 algorithm-015 algorithm-021` 复测指定输入。补充开发集含未知术语、外语、组合 emoji 和一条普通拼音句。

- 去掉 `--evaluate` 即可只运行解码和图覆盖检查。V2 从 GGUF 读取模型词表，用 `/apply-template` 和 `/tokenize` 构造前缀，向 `/completion` 请求单步原始概率。分组、输入对齐、纠错、候选扩展和排序由算法完成。定向取分依赖 llama.cpp 返回采样前概率的行为，当前测试版本为 b12648-44d50873b。
- `--evaluate` 额外使用目标做离线可达性和条件似然评价，并将同一份整句片段交给冻结转写器。后者调用聊天接口，单独计入 conversion_model_calls。
- manifest.json 保存参数和指纹。responses.jsonl 包含片段、候选和逐步轨迹。summary.json 的 covered 表示图覆盖，passed 是内部文字首选正确数，target_reachable 是中间表示能还原目标的条数，stage_one.independent_score 按基础用例平均，conversion_passed 是冻结转写正确数。limited_ids 标记触及前向或步数限制的输入。

当前为独立研究入口，HTTP 单步前向的整句延迟约为十几秒。设计和逐轮结果见 [iter-07](../52hz-docs/docs/iter-07-model-internal-decoding.md)。

2026-12-30 的 iter-10 增加输入图增量代价、候选扩展缓存和服务端多 Token 概率缓存。使用配套后端时，在上述解码命令追加 --raw-scores。63 条已完成输入的回归中，候选文字、阶段一片段和任务通过情况逐条一致，可比解码中位从 18.07 秒降至 5.75 秒。构建及启动方式见 [后端补丁说明](backend/llama-cpp/README.md)，逐轮结果见 [iter-10](../52hz-docs/docs/iter-10-v2-performance-optimization.md)。

## Structure V3 按键模型实验

V3 复用阶段一实验入口。训练用例生成和排除规则由同一 workspace 的 52hz-eval 提供。先在 52hz-eval 根目录运行以下命令，输出文件名需为新路径。

~~~bash
BENCH=/data/52hz-eval/build/benchmark
uv run python -m tools.train_input_model "$BENCH/iteration-003/cases.jsonl" \
  --exclude "$BENCH/v2-test-1000/annotations.jsonl" \
    ../52hz-models/tests/fixtures/first_stage_v1/annotations.jsonl \
    ../52hz-models/tests/fixtures/v2_open/annotations.jsonl \
  --output ../52hz-models/runs/im-v1.json
~~~

回到 52hz-models 根目录，使用上文的缓存概率后端。以下命令只复测两条按键错误样例。

~~~bash
DATASET=/data/52hz-eval/build/benchmark/v2-test-1000
uv run python experiments/v2_probe.py runs/v3-example \
  --dataset "$DATASET" --lexicon "$DATASET/lexicon.jsonl" \
  --gguf ~/.cache/52hz/models/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --input-model runs/im-v1.json --im-recall --im-scale 0.58 --input-tokens 3 \
  --beam 3 --top-k 2048 --max-calls 256 --max-steps 768 --raw-scores --evaluate \
  --ids v2-test-0061 v2-test-0062
uv run python experiments/v3_metrics.py --dataset "$DATASET" runs/v3-example
~~~

--im-recall 控制读音提案，--im-scale 控制输入模型代价，两个开关同时启用时调度还会估计剩余编辑代价。去掉 --input-model 及两个开关可走 V2。v3_metrics.py 接受多个已评价的运行目录，按 ID 交集比较首选及前三读音可达、干净输入误改和带噪音节提案召回。设计与实验细节见 [Structure V3](../52hz-docs/docs/structured-decoding-v3.md) 和 [iter-13](../52hz-docs/docs/iter-13-v3-input-model.md)。

## 结构化解码原型

使用已有 llama.cpp 服务运行整段带权搜索。实验入口为

```bash
make infer DECODER=structured PORT=8092 WORKERS=1 REQUESTS=/tmp/52hz-requests.jsonl RESPONSES=/tmp/52hz-structured.jsonl
make web DECODER=structured PORT=8092
```

输入图保留多种音节边界、读音和错误解释。搜索按模型 Token 扩展，每次扩展更新字符与原始按键的对齐，累计原始语言 log probability、输入错误代价及读音先验。候选在结束时计入 EOS 分数，按联合分数排序。默认语言模型提示词复用 hint 的原始按键、切分提示、上下文和记忆，因此联合分数需要实验校准。评测请求仅携带实际可用信息。

搜索按消耗到的输入位置分别保留 Beam，并使用已完成候选的分数上界剪枝。一次 hint 完整提议先经过同一输入图检查，再通过相同语言模型提示词进行完整文本评分，进入候选池。逐前缀和完整文本评分均使用语法约束之前的 log probability，并在请求内缓存。词语扩展从 IME_LEXICON 指定的已有语料词表与当前上下文中检索双音节词，同时保留单字路径。读音先验在新增文字后按完整文本重新计算，以处理后续词组改变多音字读音的情况。

当初稿无法通过输入图时，尝试逐个删除一个汉字生成修复候选。只保留能通过输入图的完整文本，并在 Beam 数量范围内重新评分。例如用户用例 015 在空上下文及页面默认上下文下，初稿可能多写成“联合搜索多算法”，删除多余汉字后正确全文可以进入候选池。默认上下文实测首选正确，约 20 秒；空上下文的首选仍不稳定。搜索未得到完整结果时 API 返回 422，连接故障继续返回 502。

最终候选使用统一的完整文本评分入口重排，最多预留 Beam 宽度次评分请求。候选使用后端实际生成的 Token 路径，当前仍采用最佳路径近似。109 个 Python 测试全部通过，包含多字提议修复、HTTP 422，以及空上下文和页面默认上下文的原始长句回归。

当前支持漏键、多键、重复、替换、相邻键、音节内字符交换、口音合并及句尾截断。数字、大小写英文和标点有字面路径，小写英文需要在上下文或记忆中出现。输入图使用 QWERTY 代价。空格返回首选，输入事件返回预览，More 从完整候选的对齐区间提取局部选项。选择后重评沿用现有事件契约。

重复按键片段可以通过请求字段 selected_spans 指定位置。例如第二次 lixin 的选择可以写为

```json
{"keys":"lixinlixin","selected_spans":[{"start":5,"end":10,"text":"李鑫"}]}
```

唯一子串仍兼容 selected 字段。More 重新打开当前片段时会解除该片段的既有选择约束，其他片段继续保留。

可用环境变量调整搜索预算。

| 变量 | 默认值 | 含义 |
| --- | --- | --- |
| IME_STRUCTURED_BEAM | 4 | 每轮保留的 Token 前缀数 |
| IME_STRUCTURED_ERRORS | 4 | 搜索期间最多错误操作数 |
| IME_STRUCTURED_INPUT_WEIGHT | 2 | 输入错误代价及读音先验的权重 |
| IME_STRUCTURED_PROBABILITIES | 256 | 首次读取的候选 Token 数，不足时扩大 |
| IME_STRUCTURED_MAX_CALLS | 128 | 每条输入最多评分请求数 |
| IME_STRUCTURED_MAX_STEPS | 128 | 最多输入位置队列处理轮数 |
| IME_STRUCTURED_CONDITIONED | 1 | 1 使用 hint 提示词，0 仅使用上下文及记忆 |
| IME_STRUCTURED_WORDS | 2 | 每次前缀扩展额外评分的双音节词数 |
| IME_STRUCTURED_RETAIN | 1 | 上界剪枝保留的完整候选目标数，More 使用 Beam 宽度 |

完成路径还需满足现有 max(2, round(0.3 × 汉字数)) 错误额度。search 返回完整候选、按键区间、错误操作、输入代价、读音先验、语言分数、EOS 分数、评分调用数及 limited 标记，另有完整提议的可达性和扩展、剪枝事件。最终文本和对齐都保留最佳路径。Token 扩展仍受自适应 Top-k 限制。分数及分差尚未进行置信度校准。当前空格提交首选，自动歧义询问仍待实现。完整提议生成额外调用一次模型，model_calls 统计后续评分请求。

本原型通过 HTTP 逐前缀评分，长句可能达到调用预算。后续需要批量评分、多分支 KV Cache、逐键增量、跨音节字符交换和音节块转置。读音约束只允许当前词典支持的汉字，用户词汇及设备配置还需要扩展。

2026-12-29 在本机 RTX 3090、Qwen3.8-27B Q4_K_M、单槽位上完成 8 条人工功能用例对照。结构化首选正确 8/8，hint 正确 7/8，中位耗时分别为 5262.5 ms 和 201 ms，结构化最大耗时为 15680 ms。输入错误权重 4 根据开户和开会两例调试选定，这两例包含在功能集里。该组用于检查端到端行为。详细耗时和输出保存在 runs/structured-prototype-20261229/。300 条已有带噪试跑集的实际输入图覆盖为 243/300，其中 15 条干净输入及所有单错用例均被覆盖。2 至 4 错样例均覆盖，5 错以上大部分被默认 4 次错误预算挡住。

随后按文件顺序抽测 trial-300 的前 6 条语料用例，两种解码器首选均正确 1/6。结构化搜索 4/6 达到调用预算，2/6 返回无完整结果，中位 14515.5 ms，最大 23946 ms；hint 中位 429 ms。结构化搜索的正确全文进池为 1/6。该结果表明当前 Beam 剪枝、语言模型提示和评分仍有明显缺陷，人工功能用例的通过情况尚未推广到实际语料。完整结果在 runs/structured-trial6-20261229/。

本轮改进后，用户用例 015 的浏览器实测首选为“我来试试联合搜索算法好不好用”，约 7.1 秒、38 次评分请求，未达到预算。输入权重从 4 改为 2，依据是权重 4 会把多按的 a 解释成“啊”，生成“好不啊好用”；当前值仍需更大独立验证集校准。最终按输入位置保留 Token 候选后，trial-300 前 6 条仍正确 1/6，中位 12366 ms，1 条达到预算，完整结果保存在 runs/structured-position-beam-trial6-20261229/。本轮中间版本另取 holdout-3000 前 6 条，hint 和结构化均正确 2/6，结构化有 3 条达到评分预算，结果在 runs/structured-improved-holdout6-final-20261229/。这些抽测规模有限，尚未显示整体准确率提升。

使用实际输入图复测覆盖率，以及导出盲测请求后逐条比较 hint 和 structured，可以运行

对照脚本追加 --diagnose 可在盲测推理完成后单独评分标准答案，记录输入图可达性、候选进池情况、正确前缀首次被剪枝的位置及参考全文分数。诊断调用单独计数，标准答案仅用于评测阶段。

```bash
uv run python experiments/structured_decoding.py /data/52hz-eval/build/benchmark/iteration-003/trial-300.jsonl runs/structured-coverage-new --coverage-only
uv run python experiments/structured_decoding.py /data/52hz-eval/build/benchmark/iteration-003/trial-300.jsonl runs/structured-ab-new --endpoint http://127.0.0.1:8092 --limit 6
```

## 选型回归用例

默认解码器是 `DECODER=hint`：模型提出一句文字，规则检查它，对不上再做有限的修复，不追问。算法见 52hz-docs 的[解码算法](../52hz-docs/docs/decoding-algorithm.md)。

1. **提议**：一次普通对话调用，带示例、上文、记忆和一行机械切分的音节提示（`切分：jin tian wan shang chi fan?`，`?` 标出可能按错的位置），回复就是唯一的候选。回复必须保留 `selected` 中用户选定的文字，否则退回 JSON 契约。
2. **校验**：把回复的每个字和它该敲出的按键逐一对齐。一步按键错误记 1，跨音节边界的字母颠倒也只记 1，口音合并（en/eng、平翘舌等）记 1，和按键无关的字按实际距离记。额度是 `max(2, round(0.3 × 音节数))`。总代价相同时，依次取“差两步的字”最少、改动字数最少、缺口最少的对齐：一个字只有在任何一种同样省事的对齐下都读不通时才算差得远；回复漏掉的词显示成某一位置上的一整段字母，而不是被两边的字分掉。
   用户打的标点由规则保证原样：漏掉的按位置补回去，没打的删掉，半角不写成全角。这一步不调模型，汉字不动。
3. **修复回路**：回复超出额度时进入；在额度内、但分数 ≥ 2 并且校验器有证据时也进入。证据指：有读音和按键差两步以上的字，或有连续两个以上字母没有字认领，那是回复漏了字。只差一步的字本来就是按键的合法读法，不拿去改；单个多余的字母是多敲了一下，也不提示。每轮告诉模型哪几个字对不上、按键在那里还能读成哪些音节，以及漏掉的字母在第几个字之前或之后、能读成什么。改写后的句子重新校验，分数更低才接受；有词表时（`LEXICON`）还要求没有引入语料里没见过的字组，也不能把汉字改成字母。一轮没有进展就停，最多两轮。
4. **仍然超出额度**的回复不上屏，返回 error，原文在 `rejected` 里。

`type` 返回 preview，`space` 返回 commit，不追问。每条回复带 `verify`（分数和额度）和 `repair`（进了几轮回路、修复前的原句）。音节切分只依赖内置的 424 个音节和音节频率表，`keys` 仍原样发送。

`DECODER=ranked` 是另一个解码器，分两步，不强制切分拼音，也是唯一会追问的一个。首先使用本机 `llama.cpp` 的 `/apply-template` 和 `/completion` 从原始按键生成一句完整译文，读取 token 备选概率，再从有竞争的分叉点分别续写，最多保留五个不同整句；对可能的重字优先尝试另一条路径。这是有预算的分支搜索，不是穷尽所有解释或经过校准的置信度。主动 `More` 在候选不足时还会围绕指定片段提出替代整句。

裁决器读完整候选、原始按键、上下文、记忆和已选译文，返回候选编号而非另写文本。候选池默认不弹给用户；`type` 只能预览，空格后有实质歧义才询问，`More` 必须查看指定片段。无合法候选或缺少有效局部选项时保留输入，不强行提交。`responses.jsonl` 和 Web 调用记录的 `search` 字段可检查生成顺序、最终选择和两个阶段的毫秒耗时。排在首选后的候选仅为备选，不代表概率排序。

`DECODER=direct` 是最早的一次生成，用 `make eval DECODER=direct` 复测。这些解码器用同一台模型服务，加 `DECODER=...` 即可切换，不需要重新下载模型。Web 实验台也读同一个 `DECODER`，切换后重启 `make web`。`make smoke` 仍是单请求连接检查。

`make eval` 一次完成请求导出、逐条推理和评分。每次运行打印新的 `runs/<时间>-<随机后缀>/` 目录，不覆盖旧结果：

- `requests.jsonl`：发给推理程序的盲测输入，不含标准答案。
- `responses.jsonl`：带请求 ID 的模型响应和这条请求的耗时 `ms`（毫秒，含校验和修复回路的调用）。连接失败或推理中断时，只保留 `.partial` 文件，不生成评分；模型输出不是有效 JSON 时，该条记为错误并继续评测。
- `score.json`：通过数、失败 ID 和错误提交 ID。两阶段结果另有 `sentence_search`，只统计有标准全文的用例：`in_pool / target_sentences` 是正确句进池率，`winner_correct / in_pool` 是进池后的选中率；这两项不代替交互验收。`make eval` 返回成功表示评测完整执行，不表示模型全部答对；连接、输入或报告写入出错仍会返回非零。CI 需要全部通过时用 `make eval-strict`，对已有答卷执行 `make score` 也保留严格行为。
- `failures.jsonl`：逐条列出不通过用例的请求、期望和实际回复。用 `head -1 <本次目录>/failures.jsonl | jq .` 查看第一处差异。

也可单独使用各阶段；已有完整答卷时，重新评分不需要模型服务：

```sh
make test
make requests > /tmp/52hz-requests.jsonl
make infer REQUESTS=/tmp/52hz-requests.jsonl RESPONSES=/tmp/52hz-responses.jsonl
make score RESPONSES=/tmp/52hz-responses.jsonl
```

实验结果按工作迭代分目录存放（`runs/iter-NN/`），迭代编号和记录见 52hz-docs 的[迭代记录](../52hz-docs/docs/iterations.md)；`experiments/` 里是各次对照实验的脚本。

`make test` 不下载资源，不运行真实模型。`make smoke` 可向正在运行的模型发一条测试请求，使用 `KEYS=...` 和 `CONTEXT=...` 改变输入。批量评分要求每条请求对应一条相同 `id` 的 JSONL 响应，例如：

```jsonl
{"id":"001","action":"commit","candidates":["明天开会","明天开户"]}
{"id":"003","action":"ask","focus":"kaihu","options":["开会","开户"]}
```

`preview` 和 `commit` 检查动作和首选全文；`ask` 检查询问的是哪段原始按键，以及局部选项是否一致，不要求选项顺序一致。报告单列错误提交的 ID。

[14 条手写用例](tests/fixtures/ime_cases.jsonl)覆盖同键不同语境、个人记忆、混输、`More` 和逐处消歧。另有一条日常句，按固定种子生成干净全拼和五种变体：漏键、重复、同排邻键、相邻字符交换、相邻音节交换。这 20 条均为合成样例，用于比较行为，不代表日常输入的成功率。

推理适配器按原样发送 `keys`，不补齐错漏的字母；`hint` 解码器额外附带的切分只是提示，不改动 `keys`。型号、大小写和用户输入的空格均保留。拼音是意图的线索，不要求候选逐音严格匹配；候选还应结合上下文，读起来像用户真正想说的整句话。

公开的 [sentences-ctx-v1](https://github.com/metasequoiaime/chinese-ime-lm/tree/main/eval/sentences-ctx-v1) 可作为重排对照，其固定候选池只包含正确答案已入池的用例。本仓库不分发该语料。

## 生成 benchmark

`make benchmark` 对 `BENCHMARK_CASES`（默认 52hz-eval 生成的 `benchmark/iteration-003/cases.jsonl`，全量 65,280 条）导出盲测请求、逐条推理并评分，产物在 `runs/benchmark-<模型>-<时间>-<随机后缀>/`。平时用按来源和噪声类型分层抽出的试跑集，`trial-3000.jsonl` 包含更小的 `trial-300.jsonl`。`holdout-3000.jsonl`（52hz-eval 的 `make holdout TRIAL=3000`）是和它们没有重叠的验证集：在试跑集上调出来的规则，要在它上面再量一次。

```sh
make benchmark MODEL=27b WORKERS=1 \
  BENCHMARK_CASES=/data/52hz-eval/build/benchmark/iteration-003/trial-3000.jsonl
```

`score.json` 按产品定义分开统计，分母是全部用例：

- `passed`：一次成功率，只有 `commit` 且首选全文正确才计入。
- `wrong_commits`、`asks`、`errors`：错误上屏、主动询问、没有合法输出（`hint` 下包括校验后仍然解释不了按键、没有上屏的）。
- `homophone_passing`：错误上屏里，读音和标准答案完全一样且成词的。给出词表（`LEXICON`）时才计算。
- `tolerated`：其中模型结合上文也分不出高低的，交给追问阶段解决，不计入一次成功。判断方法是把两个写法放进句子里让模型二选一（两种顺序各问一次取平均），所以评分时要用 `--judge` 指定模型服务才计算；`make benchmark` 自动带上。
- `in_pool`：正确全文是否出现在 `search.pool` 里（只有 `ranked` 有候选池），是裁判选择的上限。
- `char_error_rate`：上屏结果相对标准答案的字错率。
- `by_operation`、`by_errors`、`by_source`、`by_length`：按噪声操作、输入里的错误个数、来源和长度分组，每组都带上面各项。

`failures.jsonl` 每行是一条失败用例的 `expected` 和 `actual`。在 27B、4 并发下，`ranked` 每条约 2 秒，`hint` 每条约 0.3 秒。3000 条上，首次调用中位约 380 ms；约一半的提交会进修复回路、多一次调用（中位多 0.47 秒），其中两轮的不到一成。
