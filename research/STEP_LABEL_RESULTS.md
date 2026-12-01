# 推理时逐步修正与训练时等量标注

2026-11-28。使用现有 DeepCoder 列表执行和 Qwen3-0.6B Base，检验给真值后末答案挽回越多的步骤，是否也值得优先标注。 [实验前固定的设计](PILOT_DESIGNS.md#7-逐步修正能否指导等预算标注) · [英文初稿](STEP_LABEL_PAPER_DRAFT.md)

## 开发集上冻结的分配

窄覆盖种子 601、602 的一轮完整过程模型共评估 12,816 题。修第一步净挽回 226 题（+1.76 pp），修第二步净挽回 787 题（+6.14 pp）。表中份额以两步的非负净增益归一化。每个新划分的每种中间算子有 1,296 条独特训练题。按最近整数给第一步分配配额，再以指定种子选题。随机组全局打乱分配位置。两个混合组各有 1,894 条第一步与 5,882 条第二步标签。

| 中间算子 | 开发题数 | 第一步净挽回 | 第二步净挽回 | 诊断组第一步比例 | 第一步标签数 |
|---|---:|---:|---:|---:|---:|
| `reverse_list` | 2,448 | 35 | 40 | 46.67% | 605 |
| `sort_list` | 1,656 | 23 | 126 | 15.44% | 200 |
| `keep_positive` | 2,016 | 16 | 66 | 19.51% | 253 |
| `keep_negative` | 2,376 | 30 | 206 | 12.71% | 165 |
| `keep_even` | 2,160 | 60 | 172 | 25.86% | 335 |
| `keep_odd` | 2,160 | 62 | 177 | 25.94% | 336 |

冻结后才启动新划分训练，策略文件 SHA-256 为 `fc81fc1732c9f7c73558563abd65a9bc226eaac8360d76f47b9b80cdeb9b9421`。文件同时保留有序开发题和输入结果文件的指纹。

## 数据和预算

- 种子 714 和 719 分别有 93×72＝6,696 题和 82×72＝5,904 题。两个保留输入集彼此无交集，也与已有列表开发划分的复合训练和测试输入无交集。714 的 90 个和 719 的 79 个测试程序曾作为开发集测试程序出现。两个保留集分别有 6 个和 5 个输入值曾出现在开发集单步辅例中。这里验证新输入划分上的迁移。
- 每个划分的四组共享 108 个训练程序、7,776 条独特复合题、576 条单步辅例和批次顺序。714 的辅例含一条重复，719 的 576 条都不同。每轮 17,280 次原题曝光及 540 次更新。4 轮均为 2,160 次更新、787,968 个监督 token 与 3,939,840 个填充后的前向 token。每题相同数量的真实状态标签均编码为 6 token。过滤或切片能缩短真实列表，因此监督状态数及编码后 token 数相等，有值符号数随步骤改变。
- 每条复合训练题有两个互相独立的查询。一个只用原输入和操作程序预测末答案，另一个指定标注位置并预测对应真实状态。单步题只问其输出。四组推理都从原输入和操作程序独立生成末答案，并按六 token 块完全匹配评分。

## 新程序和新输入上的末答案

| 划分 | 轮数 | 诊断指导 | 固定第一步 | 固定第二步 | 同配额随机 |
|---|---:|---:|---:|---:|---:|
| 714 | 1 | 37.26% | 40.02% | 38.64% | 40.89% |
| 714 | 4 | 43.03% | 40.64% | 43.04% | 44.49% |
| 719 | 1 | 36.64% | 32.83% | 35.43% | 35.99% |
| 719 | 4 | 44.05% | 40.89% | 41.12% | 40.48% |

下面的差值先用逐题原始正确性计算。95% 区间在每个划分内对配对程序重复抽样 10,000 次，每次携带该程序的全部 72 个输入。它们描述固定训练结果在测试程序间的变化，未覆盖重训或更换输入划分的波动。

| 四轮配对差 | 714 差值及 95% 区间 | 714 程序胜／平／负 | 719 差值及 95% 区间 | 719 程序胜／平／负 |
|---|---:|---:|---:|---:|
| 固定第二步 − 固定第一步 | +2.40 [0.04, 4.82] pp | 39／15／39 | +0.24 [−2.52, 3.00] pp | 37／12／33 |
| 诊断 − 同配额随机 | −1.46 [−3.82, 0.91] pp | 34／14／45 | +3.57 [0.85, 6.42] pp | 42／8／32 |
| 诊断 − 固定第二步（两划分最强固定组） | −0.01 [−2.21, 2.15] pp | 44／10／39 | +2.93 [0.07, 5.89] pp | 44／8／30 |

- 开发集修第二步挽回更多，两个新划分的四轮固定组方向一致，719 的差值仅 14 题。一轮时，714 固定第二步反而落后 1.39 pp，719 则领先 2.61 pp。
- 诊断分配在 719 超过随机和两个固定组，在 714 落后随机 98 题，较最强固定组少答对一题。一轮诊断相对随机分别为 −3.63 和 +0.64 pp。按算子分配的收益随划分改变。
- 四轮已见题检查为 95.06%–97.45%，双重未见为 40.48%–44.49%。探索性地按第二个算子分组，每个划分都有 3/6 组的固定第一步在新题上高于固定第二步。各固定组训练时同时给所有算子分配同一步标签，该分析无法隔离某个算子的独立标注效应。

## ICLR 主会方法贡献评估

**当前证据不足以支撑把诊断分配作为主会方法贡献。** 设计检验了一个具体的样本外决策问题。配额匹配随机对照控制了诊断组整体偏向第二步的程度，给出了组间分配本身的检验。结果表明，全局步骤排序在四轮两个划分上方向一致，效应大小和按算子分配的价值缺乏稳定性。ICLR 的官方指南要求证据能支撑主张，并能为社区提供有意义的新知识。 [ICLR 2027 审稿指南](https://iclr.cc/Conferences/2027/ReviewerGuidelines)

执行子目标、推理轨迹干预和主动选择过程标签已有先例。本轮可定位的增量，是将**同一题内选哪一步**作为独立的预算问题，并对推理修正的预测力作等预算检验。更晚的真状态能绕过上游错误，推理修正收益因此会混合状态本身的执行价值和绕过上游的收益。训练标签的价值还取决于该状态是否容易学习，以及与末答案的训练信号能否迁移。 [相关工作](LITERATURE.md#从推理干预到标注分配)

可写成一项受控的混合结果。边界是单一模型与算子域、两个新输入划分、每个划分一套随机分配，以及从完整轨迹探针到独立查询训练的接口差异。开发探针还需要完整轨迹标签与额外推理，等预算结论只涵盖正式训练。若主张通用标注策略，当前缺少独立模型或任务上的同向比较、重训波动估计和包含开发成本的预算核算。

## 复现

Quant-Beta 上分别使用两个 RTX 5090 并行训练独立配置。结果包含实际 GPU UUID、逐题正确性、数据和分配指纹。运行时为 PyTorch `2.12.0+cu130`、CUDA `13.0`、Transformers `5.10.2`、NumPy `2.4.6`、Tokenizers `0.22.2`。DeepCoder 源版本、Qwen 权重和 tokenizer 文件沿用前轮，已重新核对 SHA-256。 [DeepCoder 数据审计](LIST_DOMAIN_RESULTS.md#数据和预算审计) · [Qwen 固定版本与文件指纹](COUPLED_INPUT_RESULTS.md#复现)

从项目根目录在有开发结果 JSON 的环境执行。首次写出在 GPU UUID 序列化时报错，按原配置重跑。两份 `*.serialization_failure.log` 和部分 JSON 均保留在 `runs/step_labels/`。

```sh
set -eu
trial_python=/home/zihan/projects/gl_research/arxiv_innovation/.venv/bin/python
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -p runs/step_labels
"$trial_python" -B experiments/7_1_allocate_step_labels.py freeze

run_queue() {
  trial_gpu=$1
  shift
  for pair in "$@"; do
    CUDA_VISIBLE_DEVICES="$trial_gpu" "$trial_python" -B experiments/7_1_allocate_step_labels.py train \
      --seed "${pair%_*}" --arm "${pair#*_}" --output "runs/step_labels/${pair}.json" \
      > "runs/step_labels/${pair}.log" 2>&1 || return "$?"
  done
}

run_queue 0 714_guided 714_random 719_first 719_second &
trial_pid_0=$!
run_queue 1 714_first 714_second 719_guided 719_random &
trial_pid_1=$!
wait "$trial_pid_0"
wait "$trial_pid_1"
"$trial_python" -B experiments/7_2_summarize_step_labels.py
```

机器可读汇总为 `runs/step_labels/7_2_summary.json`。训练数据、测试数据及分配指纹在各组 JSON 中，代码、外部输入和冻结策略的指纹在 `runs/step_labels/7_1_input_fingerprints.sha256`。 [训练](../experiments/7_1_allocate_step_labels.py) · [结果审计与程序配对](../experiments/7_2_summarize_step_labels.py)

## 种子敏感性复现

沿用原始开发策略和两个划分。以新训练打乱顺序重复诊断组。随机组交叉两套训练打乱顺序和两套全局标签置换。两套置换都保持第一步 1,894 条、第二步 5,882 条。各划分的重复配置沿用原诊断和随机组的 RTX 5090。每种种子只增加一个水平，结果用来检查敏感性。 [预定设计](PILOT_DESIGNS.md#8-覆盖与中间状态的复现及标注种子敏感性)

| 四轮诊断减同配额随机 | 原训练序、原置换 | 原训练序、新置换 | 新训练序、原置换 | 新训练序、新置换 |
|---|---:|---:|---:|---:|
| 714 | −1.46 pp | −1.00 pp | −2.79 pp | +1.11 pp |
| 719 | +3.57 pp | +2.90 pp | −2.64 pp | −2.08 pp |

保持诊断标签不变而换训练顺序，714 的准确率从 43.03% 降至 40.62%，719 从 44.05% 降至 37.74%。719 相对原随机置换的优势同时从 +3.57 变为 −2.64 pp。714 在新训练顺序下，仅换随机标签置换就使随机组从 43.41% 降到 39.52%，诊断相对随机由负转正。一轮也记录了更大的单格变化，例如 714 原训练序下只换置换，随机组从 40.89% 降至 32.48%。四轮已见题检查为 91.74%–98.69%。两因素的结果说明原有一赢一输还随训练顺序和随机分配改变。八个对比复用同一划分和诊断运行，是敏感性对照。

保留原始 `runs/step_labels/7_1_policy.json` 与第 7 节的正式结果，随后执行下面的队列。

```sh
set -eu
trial_python=/home/zihan/projects/gl_research/arxiv_innovation/.venv/bin/python
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -p runs/step_labels/repeats

run_repetitions() {
  export CUDA_VISIBLE_DEVICES=$1
  trial_seed=$2
  train_repeat guided_t1 guided --shuffle-seed "$((53600 + trial_seed))" &&
  train_repeat random_t0_a1 random --random-seed "$((58700 + trial_seed))" &&
  train_repeat random_t1_a0 random --shuffle-seed "$((53600 + trial_seed))" &&
  train_repeat random_t1_a1 random --shuffle-seed "$((53600 + trial_seed))" \
    --random-seed "$((58700 + trial_seed))"
}

train_repeat() {
  trial_cell=$1
  trial_arm=$2
  shift 2
  trial_out="runs/step_labels/repeats/${trial_seed}_${trial_cell}"
  "$trial_python" -B experiments/7_1_allocate_step_labels.py train --seed "$trial_seed" \
    --arm "$trial_arm" --output "$trial_out.json" "$@" > "$trial_out.log" 2>&1
}

run_repetitions 0 714 &
trial_pid_0=$!
run_repetitions 1 719 &
trial_pid_1=$!
wait "$trial_pid_0"
wait "$trial_pid_1"
"$trial_python" -B experiments/8_2_summarize_allocation_repeats.py
```

完整准确率、逐程序配对和种子变化保存在 `runs/step_labels/repeats/8_2_summary.json`。

719 的 `random_t0_a1` 在保存 JSON 并打印 `done` 后于进程退出时收到段错误。队列先接续两个未运行配置。最终逐测试集核验发现该产物的辅助测试集 `seen_new_input` 指纹与生成器不一致。保留 `*.audit_failure.*` 原始产物和日志及一次补跑启动段错误的日志。在同一卡按同种子成功补跑，使用核验全部通过的产物汇总。成功补跑与首次运行的两个检查点逐题正确性完全一致。
