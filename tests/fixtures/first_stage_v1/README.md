# 第一阶段小测试集 V1

本数据用于研究拼音切分、初步纠错和混输识别如何影响第二阶段的全文转换。当前有 21 条基础用例、24 条输入、49 份人工参考切分和 25 份音节粒度对照。标注由助手起草，状态为 `assistant_draft`，待逐条讨论。

## 当前范围

2026-12-30 用户确认当前纠错保持音节顺序，支持局部按键错误和口音变化。009 的音节内相邻字母交换继续评价。012 的 shufaru 到 shurufa 属于音节块重排，标为 out_of_scope，留作观察记录。

阶段一实验默认单列 017—019，再按 scope 跳过 012，当前主集合为 17 条基础用例、20 条输入。历史实验数字沿用当时的范围，新实验在 manifest 中记录范围。固定第二阶段的提示、示例和转换契约仍采用 strict-transcription-v2。

## 文件

| 文件 | 内容 |
| --- | --- |
| inputs.jsonl | 第一阶段可用的原始输入、上下文和个人记忆 |
| annotations.jsonl | 基础用例关联、字面区间、参考读音、切分示例、已知错误和最终期望 |

模型或第一阶段算法读取 `inputs.jsonl`。人工参考切分供第二阶段对照实验使用，评分程序读取 `annotations.jsonl` 中的目标和注释。

输入沿用[算法设计用例集](../algorithm_cases_v1.jsonl)中的 21 条用例。原始用例的提交事件属于相应交互方案，第一阶段数据只提取 `id`、`keys`、`context` 和 `memory`。

## 参考切分的含义

每条参考读音包含 `segmentations` 和 `syllable_control`。`segmentations` 是手工选择的词、短语和音节混合边界，`syllable_control` 用于细粒度对照。参考读音由完整目标文本按词组读音转换得到。

一个输入可以有多个合格输出，参考示例还可以继续补充。评价关注输入信息保真、片段可理解性、合理解释的保留，以及固定第二阶段上的全文效果和耗时。

当前大部分读音有两种人工参考切分。`algorithm-014` 的中文片段被英文分隔，只准备了一种词级参考。

`algorithm-018` 同时记录“明天开户”和“明天开会”的参考读音，分别包含保持 `kaihu` 和恢复 `kaihui` 的解释。其他纠错参考记录目标读音，算法输出仍需要结合下游表现判断。例如 `algorithm-016` 保留 `kaihu` 时，会议上下文可能帮助第二阶段恢复“开会”。

## 字面内容与错误坐标

`literal_spans` 使用原始 `keys` 的字符位置，包含起点、终点和需要保留的文本。区间采用 Python 字符串的左闭右开索引，英文大小写、数字和标点均按原样记录。

每条 `reference_readings` 保存 `reference_keys` 及 `noise_ops`。错误操作的位置基于去掉拼音分隔空格后的参考按键串，操作方向为参考按键到实际输入。按位置从后向前应用这些操作，应得到输入去掉分隔空格后的字母及标点序列。

当前用例中的 ASCII 空格全部承担拼音分隔作用。英文短语中的字面空格留待后续用例讨论。

## 人工参考切分审阅表

编号沿用基础用例。歧义用例 018 分别列出两种读音。表中参考均采用纠错后的目标读音，其他输出形式还需结合下游效果评价。

| 编号 | 人工参考 A | 人工参考 B |
| --- | --- | --- |
| 001 | `jintian wanshang chi shenme` | `jintianwanshang chishenme` |
| 002 | `ruguo mingtian xiayu women jiu ba huodong gaidao shinei deng tianqi hao yidian zai yiqi chuqu zouzou` | `ruguo mingtianxiayu women jiuba huodong gaidaoshinei deng tianqi haoyidian zai yiqi chuquzouzou` |
| 003 | `women zhoumo qu xian` | `women zhoumo qu xi an` |
| 004 | `yinyuehui jieshu hou women qu yinhang` | `yinyue hui jieshuhou women qu yinhang` |
| 005 | `wo xiang mai yiben shu` | `woxiang mai yi benshu` |
| 006 | `jintian wanshang youdian leng` | `jintianwanshang you dian leng` |
| 007 | `qing ba zhege wenjian fagei wo` | `qingba zhe ge wenjian fa geiwo` |
| 008 | `wo xiang he yibei kafei` | `woxiang he yi bei kafei` |
| 009 | `women mingtian zaijian` | `women mingtian zai jian` |
| 010 | `wo mingtian qu shanghai` | `wo ming tian qu shanghai` |
| 011 | `women zhengzai taolun zhege wenti` | `women zheng zai taolun zhe ge wenti` |
| 012 | `wo xiang shishi zhege shurufa` | `woxiang shishi zhege shuru fa` |
| 013 | `wo lai shishi lianhe sousuo suanfa haobuhao yong` | `wolai shishi lianhe sousuo suanfa haobuhaoyong` |
| 014 | `qing Codex kan PR-239 de bug` | 待补充 |
| 015 | `qingba 3.14 gaicheng 3.15 ， xiexie ！` | `qing ba 3.14 gai cheng 3.15 ， xie xie ！` |
| 016 | `mingtian kaihui` | `ming tian kaihui` |
| 017 | `mingtian kaihu` | `ming tian kaihu` |
| 018 kaihu | `mingtian kaihu` | `ming tian kaihu` |
| 018 kaihui | `mingtian kaihui` | `ming tian kaihui` |
| 019 | `mingtian zhao lixin kaihui` | `mingtian zhao li xin kaihui` |
| 020 | `qing ba wenjian fagei wo` | `qingba wenjian fa geiwo` |
| 021 | `wo xiang changshi yixia wo de xin xiangfa ， shishi viterbi suanfa` | `woxiang changshi yixia wode xin xiangfa ， shi shi viterbi suanfa` |

## 同句对照

`algorithm-021` 有四条输入，均关联相同的 `base_id`。

| 变体 | 输入 |
| --- | --- |
| original | woxiang changshiyixia wodexinxiangfa，shishiviterbi suanfa |
| grouped | wo xiang changshi yixia wode xinxiangfa，shishi viterbi suanfa |
| joined | woxiangchangshiyixiawodexinxiangfa，shishiviterbisuanfa |
| neighbor | woxisng changshiyixia wodexinxiangfa，shishiviterbi suanfa |

`grouped`、`joined` 和 `neighbor` 是人工构造的对照，`neighbor` 记录了 `xiang` 到 `xisng` 的相邻键错误。最终汇总按基础用例分组，同时展示组内变体结果，避免同一句话的变体数量主导总分。

## 评分约定

固定第二阶段的模型、提示词模板和生成配置，分别输入原始按键和第一阶段整理后的整句序列。使用预先标注的 `expected` 判断成功。正确提交要求首选全文及动作一致，正确询问要求待确认片段和选项集合符合标注。

主分数采用按基础用例平均的任务成功率。先在同一 `base_id` 的输入变体内部平均，再在 21 条基础用例之间平均。正确询问计入任务成功，报告同时列出正确提交与正确询问数量。

逐条比较原始输入基线，记录修对、改坏、同时成功和同时失败，并报告基线分数与分数差值。调用失败、缺失结果和无有效输出计为任务失败。

诊断项包括字面内容保留、已知纠错及其他信息变化、连接后的序列到合理参考读音集合的最小归一化 Levenshtein 距离，以及两个阶段和端到端的耗时。参考切分用于观察不同合理边界对下游的影响，模型 Token 数作为成本记录。

已开展原始分组、人工切分、LLM 类型化提议及反馈候选的实验级评分。候选图的消费方式、自动询问和完整成本统计仍需完善。公式、权重和运行记录要求见 [Structure V2 评分方案](../../../../52hz-docs/docs/structured-decoding-v2.md#第一阶段评分方案-v1)。

## 检查与后续实验

在模型仓库根目录运行数据一致性检查。

```sh
uv run python -B -m unittest discover -s tests -p test_first_stage_cases.py -v
```

检查覆盖输入字段、基础用例关联、参考拼音、切分重组、字面区间和已知错误重放。

下一步可以固定第二阶段的模型、提示词和生成配置，比较原始分组、人工词级切分、另一种合理切分及音节粒度对照。人工切分使用了目标文本信息，实验结果反映给定这些参考输入时第二阶段的能力。实际第一阶段的端到端质量需要另行测量。

现有对照入口位于模型仓库的 experiments/first_stage_probe.py、experiments/first_stage_candidates.py、experiments/first_stage_feedback.py 和 experiments/first_stage_rescore.py。各脚本支持 --help，运行参数与结果解释记录在 [iter-06](../../../../52hz-docs/docs/iter-06-first-stage-design.md)。

### 固定转写后端

strict-transcription-v2 位于 experiments/second_stage.py，接收完整类型化序列，使用精确读音与字面复制的生成约束，再独立检查输出。标点、英文大小写、数字、其他语言与 emoji 由字面片段保留，阶段一在实验中承担拼音纠错。

experiments/second_stage_probe.py 提供人工参考和冻结自动输出的对照，默认单列 017—019。报告 target_reachable、全文是否正确、invalid_representation 与 backend_failure，便于定位第一阶段信息损失和第二阶段同音选字问题。

```sh
uv run python experiments/second_stage_probe.py runs/iter-06/strict-transcription-new \
  --source runs/iter-06/aligned-20261230/responses.jsonl
```

人工参考使用评分标注进行校准，自动路径读取保存的阶段一片段。运行目录中记录模型、固定示例、后端源码指纹和完整请求。该后端的契约与旧版允许纠错的第二阶段不同，结果需注明后端版本与测试范围。

设计背景见 [Structure V2](../../../../52hz-docs/docs/structured-decoding-v2.md)。
