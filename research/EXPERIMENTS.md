# 实验记录

所有结果均在 Quant-Beta 上生成。所有脚本在项目根目录运行。原始输入位于 `data/raw/`，运行结果位于 `runs/`，两个目录均排除在 Git 之外。

## 1. 组合覆盖结构

代码为 [1_1_composition_support.py](../experiments/1_1_composition_support.py)。实现 70,731 参数的两层 causal Transformer，单卡 BF16 训练。双卡交替分配种子和覆盖结构。本轮日志记录 72 次训练，计时合计 727.674 秒，峰值 PyTorch 张量显存约 0.076 GiB。CUDA 上下文独占显存另外计入 `nvidia-smi` 的系统读数。随机算子、模型初始化、打乱顺序和覆盖立方分别设种子。

各臂 3,080 个训练样本、256 个训练程序与 264 个单步样本。每个程序枚举 11 个初态。共有 1,056 条共同未见测试输入和 1,056 条共同已见的训练输入。对 16 个任务种子，三步程序之间无完整签名重复，也未与恒等、单步或合法的较短顺序组合重合。每个位置的前状态、当前算子、后状态的边缘计数由双射与平衡支持保证相同。每个待测程序的训练距离直方图也逐一验证相同。由单步样本构建的查表执行器在共同测试上为 100%，均匀猜测基准为 9.09%。

| 监督及训练阶段 | 块状支持 | 分散支持 | 分散减块状 |
|---|---:|---:|---:|
| 分步，首轮 60 epoch，未见末状态 | 100.00% | 100.00% | 0.00 pp |
| 分步，重复轮 8 epoch，未见末状态 | 96.33% | 95.88% | −0.45 pp |
| 分步，重复轮 60 epoch，未见末状态 | 100.00% | 100.00% | 0.00 pp |
| 仅末状态，120 epoch，未见末状态 | 9.81% | 18.23% | +8.42 pp |
| 仅末状态，240 epoch，未见末状态 | 9.71% | 19.09% | +9.39 pp |
| 仅末状态，240 epoch，共同已见拟合 | 97.25% | 99.12% | +1.87 pp |
| 仅末状态，240 epoch，原子样本拟合 | 97.73% | 99.20% | +1.47 pp |

每个数是 8 个种子的等权平均。首轮种子为 11、22、33、44、55、66、77、88。后两轮用 101–108。仅末状态监督第 240 epoch 的 8 个配对差全部为正，范围 +6.25 至 +12.59 pp，描述性配对 t 区间为 +7.45 至 +11.32 pp。区间只反映这一合成设置的种子间变化。分步臂在第 32 epoch 的分散支持有一个种子暂时降至约 94.13%，两个支持在各自终点都达到 100%。全轨迹和 teacher-forced 指标在完整分步监督终点同样为 100%。

| 仅末状态监督及支持 | 三个方向的平均谱有效秩 | 未见准确率 | 已见拟合 |
|---|---:|---:|---:|
| 块状 | 1.000 | 9.71% | 97.25% |
| 交换 10 个立方 | 2.698 | 14.87% | 96.14% |
| 交换 20 个立方 | 3.493 | 18.34% | 97.27% |
| 交换 30 个立方 | 3.463 | 17.47% | 98.09% |
| 分散 | 3.033 | 19.09% | 99.12% |

中间支持的平均表现都超过块状，排序与谱有效秩不单调。谱是一组描述性特征。正式验证需对不同任务、支持生成机制与模型开展事先规定的样本外预测。两种监督的梯度信号、输出序列和长度不同，当前证据支持在两种监督各自内部比较支持结构。先导的主要外推限制是模型小、任务只有随机双射、末状态组绝对准确率仍低。

逐种子 JSON 在 `runs/1_1_*.json`，聚合为 `runs/1_1_composition_summary.json`。可在每个 GPU 上改 `CUDA_VISIBLE_DEVICES` 并并发执行任意独立配置。

```sh
mkdir -p runs
gpu_python=/home/zihan/projects/gl_research/arxiv_innovation/.venv/bin/python
CUDA_VISIBLE_DEVICES=0 "$gpu_python" -B experiments/1_1_composition_support.py \
  --supervision final --arm diffuse --seed 101 --epochs 240 \
  --checkpoints 8 18 32 60 120 --output runs/1_1_final_diffuse_101.json
```

首轮完整监督为 `--supervision steps --epochs 60`。加 `--checkpoints 8 18 32 60` 重复第二轮完整监督。直接监督按示例覆盖 `block` 与 `diffuse`。中间结构取 `trade_10`、`trade_20`、`trade_30`，记录 60、120、240 epoch。终点在程序中始终记录。

## 2. 延迟风险可辨识性

代码为 [1_2_delay_identifiability.py](../experiments/1_2_delay_identifiability.py)，输出 `runs/1_2_delay_identifiability.json`。同一批 600 个 iid 个体，16,000 次 Monte Carlo，seed 20261128。稳定风险 10%，备择风险 20%。纯反馈漂移情景的风险保持 10%。二阶段自然反馈的早期年龄为 1，成熟年龄为 6。按稳定参照的独立模拟校准自然到达似然检验。风险上升与纯反馈漂移在早期的三类别分布完全相同，且两种情景使用相同三分类计数模拟，代码逐批断言一致。

| 检测方法 | 稳定虚警 | 纯反馈漂移虚警 | 风险上升检出 |
|---|---:|---:|---:|
| 自然到达似然 | 4.77% | 99.61% | 99.61% |
| 32 次全体均匀审核且只用审核标签 | 3.71% | 3.54% | 46.89% |
| 32 次全体均匀审核并利用已到达真值 | 0.34% | 0.23% | 30.03% |
| 32 次待返队列均匀审核并利用已到达真值 | 0.28% | 0.22% | 68.96% |
| 成熟标签检验 | 4.80% | 4.58% | 100.00% |

自然到达检验的优劣取决于反馈机制假设。两种与自然到达合并的审核方法用相同的保守阈值构造。纯审核检验的实际虚警不同。完整预算序列包括 0、8、16、32、64、128，不做逐时间点虚警保证。理论范围限于单个早期截面和理想审核。下一阶段算法需要显式描述合法的审核可用性和序贯校准。

```sh
OPENBLAS_NUM_THREADS=1 /home/zihan/projects/gl_research/arxiv_innovation/.venv/bin/python -B \
  experiments/1_2_delay_identifiability.py
```

## 3. 列表局部探索

代码为 [1_3_slate_logging.py](../experiments/1_3_slate_logging.py)，输出 `runs/1_3_slate_logging.json`。六个二元槽位。每方案有 15,000 条既有日志和 1,200 条新增探索日志。每槽的新增扰动概率都是 1/3。2,000 次 Monte Carlo，seed 20261128，用 Hoeffding 联合区间加指定的目标差残差界 0.025。

| 指标 | 均匀配对 | 按目标差配对 |
|---|---:|---:|
| 平均关键对子日志 | 79.8 | 400.0 |
| 平均区间半径 | 0.1484 | 0.0986 |
| 正差 +0.130 的判定率 | 20.90% | 98.35% |
| 负差 −0.120 的判定率 | 16.20% | 98.45% |
| 近零差 +0.005 的判定率 | 0.00% | 0.00% |
| 残差界失配时的错误判定率 | 19.75% | 98.00% |

前三个情景经验覆盖 100%。失配世界对所有 Hamming 距离不大于 2 的动作，均与正差世界有相同点击概率，但策略真差为 −0.0288。提高采样效率压缩了随机误差，也放大了在不可辨识残差上过度外推的后果。当前奖励机制为已知关键槽位的合成正对照。另核对 [Criteo Banner Filling 官方样本](https://www.cs.cornell.edu/~adith/Criteo/sample.txt)，哈希为 `8b3e2fde7a39a1b9f5b81c0c2d44d9caff2038efa2a830c1a2edf953e7b524fa`，仅做格式与重叠核对。

```sh
OPENBLAS_NUM_THREADS=1 /home/zihan/projects/Quant/.venv/bin/python -B experiments/1_3_slate_logging.py
```

## 4. Criteo 真实反馈时钟

代码为 [1_4_criteo_delay_replay.py](../experiments/1_4_criteo_delay_replay.py)。Parquet 修订为 `a8bfbf89a613394ee996f511f029be3adce84906`。各分片 SHA256、源版本和时间定义位于 `runs/1_4_criteo_delay_replay.json`，逐日结果位于同名 CSV。

前两片的 570 万曝光中有 199.564 万点击曝光。每个 UID 仅保留片内首次点击曝光，以曝光时间作为起点。观察窗以样本最后曝光时间右截断，扔掉不能完整成熟的日桶，按固定 3 天和 7 天定义正例。3 天主比较有 7 个完整日、915,802 UID。各日成熟转化率为 5.184%–6.159%。成熟正例 1 小时内返回占 52.05%–57.99%，24 小时内占 74.04%–78.54%，组中位数等待为 20.97–43.00 分钟。

按前两天固定 1 小时返回率，第 4 日（从零开始）成熟转化率估计为 5.664%，真实值为 5.245%。用真实参考率 5.862% 比较，早期估计对应下降 0.198 pp，实际下降 0.617 pp。7 天敏感性分析有 3 个完整日，1 小时内返回占 39.26%–41.95%。pandas/pyarrow 与 DuckDB 两套实现独立核对了所有 10 条分桶结果。数据记录的是点击曝光至记录转化时长。变化可能来自活动或样本构成，结论限于描述和固定时钟的回放误差。

```sh
mkdir -p data/raw runs
for i in 0000 0001; do
  curl -fL "https://huggingface.co/datasets/criteo/criteo-attribution-dataset/resolve/a8bfbf89a613394ee996f511f029be3adce84906/default/train/$i.parquet" \
    -o "data/raw/criteo_attribution_train_$i.parquet"
done
/home/zihan/projects/Quant/.venv/bin/python -B experiments/1_4_criteo_delay_replay.py
```

## 5. 固定保留集下的输入覆盖与过程监督

同一测试题、同一训练组合与单步样本、等样本曝光和等更新数。两个数据划分在 Gemma 上交叉测试两种复合输入覆盖与两种监督，再用一轮及四轮的纯末答案对照检验训练预算。Qwen 在宽覆盖下复核一轮的三种监督。全部 20 个完整训练配置进入汇总，包含逐程序配对、训练与测试预算核对、单步重叠审计及状态干预。输出为 `runs/coupled/5_2_coupled_summary.json`。 [设计](COUPLED_INPUT_DESIGN.md) · [结果和复现命令](COUPLED_INPUT_RESULTS.md)

## 6. DeepCoder 输入覆盖和逐步修正

Qwen 在两个列表数据划分中交叉训练两种输入覆盖和两种监督。保留一轮和四轮检查点，四个过程模型在所有双重未见题上执行四种状态修正对照。另新增两个 Qwen 字符串过程窄覆盖配置，复用先前的宽覆盖配对。汇总重建数据，验证预算和逐程序效应，输出 `runs/list_domain/6_2_list_domain_summary.json`。 [设计](LIST_DOMAIN_DESIGN.md) · [结果和复现命令](LIST_DOMAIN_RESULTS.md)

## 7. 等标注量的步骤分配

开发种子 601、602 的第一轮窄覆盖过程结果用于冻结规则。新划分 714、719 各比较按诊断分配、固定第一步、固定第二步和打乱诊断配额。每个复合题共享末答案标签并读取一个中间状态标签。各组同题、同序、同预算，四轮 2,160 次更新、787,968 个监督 token。末答案查询在训练与评估均从原题独立预测。分别报告第 1 和第 4 轮的新程序新输入完全匹配率，第 4 轮为主终点。 [预定设计](PILOT_DESIGNS.md#7-逐步修正能否指导等预算标注) · [结果和双卡复现命令](STEP_LABEL_RESULTS.md)

两张 RTX 5090 均完成四个配置，八份正式结果合计 1,640.529 秒。四轮的固定第二步相对固定第一步为 +2.40、+0.24 pp，诊断相对同配额随机为 −1.46、+3.57 pp。714 一轮时固定步骤的排序反转。四轮已见题拟合为 95.06%–97.45%。逐题结果、执行日志、冻结策略和输入指纹在 `runs/step_labels/`。汇总器重建数据和标签分配，验证等预算，输出 `runs/step_labels/7_2_summary.json`。首次两份写出失败日志和部分产物也保存在该目录。

## 8. 覆盖复现与种子敏感性

对 601、602 的复核使用两个模型都自然答对第一步的公共题，再限制为精确第二步转移从未出现在两组训练集的题。602 在此子集的覆盖差由 9.21 缩到 2.18 pp，601 由 0.79 缩到 0.48 pp。新程序支持与新输入的 825、848 配对用两个 RTX 5090 各跑完一对，四个配置共 1,211.571 秒。四轮自由生成覆盖差为 +2.43 和 +7.20 pp，给对第二步让同预填条件下的覆盖差缩小 0.82 和 1.63 pp。保留 825 一轮的 −3.46 pp 自由生成覆盖收益。训练预算和程序签名核验见 `runs/coverage_recheck/8_1_new_coverage.json`。 [设计](PILOT_DESIGNS.md#8-覆盖与中间状态的复现及标注种子敏感性) · [结果与复现](COVERAGE_RECHECK_RESULTS.md)

等标注量的诊断和随机在 714、719 各增加四个四轮配置，八个有效运行合计 1,639.173 秒。两步标签量和基线一致。719 固定分配只换两组共享的训练顺序时，诊断相对随机由 +3.57 pp 变为 −2.64 pp。714 在新训练序下仅换随机分配也翻转相对排序。逐题测量、种子、原始和失败产物保存在 `runs/step_labels/repeats/`，其中一次退出段错误产物因一份辅助测试集指纹不符而用同卡补跑替代。 [种子比较与复现](STEP_LABEL_RESULTS.md#种子敏感性复现)

## 9. 末步残差与状态替换

CPU 审计通过第 8 节清单 9 项输入文件 SHA256 校验。按历史题序复算出第 8 节整份逐划分摘要，核对数据元信息、训练和测试行指纹、配对预算。首次比较将 JSON 读回的列表直接与 Python 元组比较，在结果写出前退出。修正为按同一 JSON 结构比较后通过。历史逐题结果、旧日志和标注失败产物均已保留。848 末步精确转移双边未见子集为 3,389 题，差距 +9.38 pp，对全体贡献 +4.85 pp。602 相应为 2,940 题、+3.20 pp、+1.48 pp。 [分层结果](TERMINAL_MECHANISM_RESULTS.md) · [预定设计](PILOT_DESIGNS.md#9-正确状态给定后的末步执行)

```sh
trial_python=/home/zihan/projects/gl_research/arxiv_innovation/.venv/bin/python
CUDA_VISIBLE_DEVICES='' "$trial_python" -B experiments/9_1_audit_terminal_transitions.py
"$trial_python" -B experiments/9_4_plot_coverage_repairs.py
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  "$trial_python" -B experiments/9_5_preflight_string_splits.py
```

主图以历史摘要为源，183 × 95 mm，导出可编辑的 PDF、SVG、600 dpi PNG 及精确数值 CSV，文件名前缀 `runs/terminal_mechanism/9_4_figure_1`。版本为 NumPy 2.4.6、Matplotlib 3.10.9、PyTorch 2.12.0+cu130、Transformers 5.10.2。独立字符串划分和预算的 CPU 预审位于 `runs/terminal_mechanism/9_5_string_preflight.json` 与同名前缀日志，含候选 1011 的排除记录。

### 列表作业接续

2026-11-29 10:52（UTC+8）启动，使用独立 `tmux` socket `ai_lab_terminal` 的 `terminal-mechanism` 会话 `$0`、窗格 `%0`，server PID `60293`。实际启动命令如下，从项目根目录运行。清单 `runs/terminal_mechanism/9_2_inputs.sha256` 固定了训练代码、模型、分词器、DeepCoder 源与历史结果，控制器开始和末尾各核验一遍。

```sh
tmux -L ai_lab_terminal new-session -d -s terminal-mechanism \
  'sh experiments/9_2_run_terminal_mechanism.sh > runs/terminal_mechanism/9_2_controller.log 2>&1; trial_status=$?; printf "%s\n" "$trial_status" > runs/terminal_mechanism/9_2_controller.exit; exit "$trial_status"'
```

GPU 0 `GPU-11e3e573-d028-41f7-5f02-5d655db5971a` 跑 602，GPU 1 `GPU-ed99edec-59db-f094-1d4e-cb4f654f0880` 跑 848。每张卡先窄后宽。每配置路径基名为 `runs/terminal_mechanism/qwen_process_{6,12}_{602,848}`，各自产生 `.json`、`.log`、`.exit`。列表干预的配对计划分别为 892、894 对，对应 4,460、4,470 次末答续写/臂。

11:03 完成。四个训练退出码及 `9_2_controller.exit` 均为 0，累计 1,222.133 秒。四份 JSON 通过训练与评估预算、行序与题对指纹、检查点和日志核验。第一、第四轮所有历史自由生成与前缀预填末答正确性标记逐题相同。汇总 `runs/terminal_mechanism/9_3_terminal_intervention.json` 包含各条件逐程序和末算子跟随率、固定前缀换上下文的配对变化、描述区间和反例。 [结果](TERMINAL_MECHANISM_RESULTS.md#状态替换和原始输入对照)

### 字符串独立验证作业接续

2026-11-29 11:04（UTC+8）启动。列表汇总和 [冻结预测](PILOT_DESIGNS.md#字符串独立验证的冻结预测) 已写入启动指纹清单。控制器启动与结束均核验 `runs/string_validation/9_6_inputs.sha256`，预测快照为 `runs/string_validation/9_6_locked_design.md`。实际启动命令如下，从项目根目录运行。

```sh
tmux -L ai_lab_terminal new-session -d -s string-validation \
  'sh experiments/9_6_run_string_validation.sh > runs/string_validation/9_6_controller.log 2>&1; trial_status=$?; printf "%s\n" "$trial_status" > runs/string_validation/9_6_controller.exit; exit "$trial_status"'
```

`ai_lab_terminal` 的 `string-validation` 会话 `$0`、窗格 `%0`、server PID `61670`、窗格 PID `61672`。server 已独立挂在 PID 1 下，无附着客户端。GPU 0 `GPU-11e3e573-d028-41f7-5f02-5d655db5971a` 跑 1008 的顺序种子 44608、54608，GPU 1 `GPU-ed99edec-59db-f094-1d4e-cb4f654f0880` 跑 1017 的 44617、54617。每个训练顺序按窄、宽串行。截至 11:06，`1008/44608/6` 和 `1017/44617/6` 均已写出第 1 轮日志且继续训练，已完成配置 0/8。其余六个配置由会话队列接续。各臂文件以 `runs/string_validation/qwen_process_<width>_<split>_<order_seed>` 为基名，写 `.json`、`.log`、`.exit`。保留判定前预测原文和全部作业产物。

预定完成需要八个配置、八份完成日志与八个零退出码，固定指纹和匹配训练与评估预算通过，并由 `experiments/9_6_summarize_string_validation.py` 生成 `runs/string_validation/9_6_string_validation.json`。逐划分和逐训练顺序对照冻结阈值，再写英文稿。若有失败，保留失败日志，核对同划分其余结果，按原参数补跑缺失配置。

原作业在 11:16 以 139 退出。1017 的 `44617/12` 于 11:07 启动即段错误，未写出 JSON，原始 `.log` 和 `.exit` 保存于 `runs/string_validation/9_6_initial_failure/`。1008 四份原配置结果已通过冻结的计算与数据审计。1017 的 `44617/6` 正常退出并保留完整产物。1008 仅换第二步的两个配对差为 0.00、+1.97 pp，均值 +0.98 pp，未达到冻结的 +2.00 pp 划分均值阈值。两个固定状态换输入对照中，各臂跟随率净变化绝对值均小于 0.5 pp。两配对的分层产物为 `runs/string_validation/9_6_partial_audit_1008.json`。

13:54 在原 GPU 1 依次补跑 `1017/44617/12`、`1017/54617/6`、`1017/54617/12`。训练与评估保持冻结配置，增设 `PYTHONFAULTHANDLER=1` 以记录再次启动失败的 Python 堆栈。恢复脚本为 `runs/string_validation/9_6_resume_1017.sh`，正常结束后自动核验并汇总八份产物。`string-validation-retry` 会话 ID `$0`，窗格 `%0`，server PID `68577`，父进程 PID 1。启动命令如下。

```sh
tmux -L ai_lab_terminal new-session -d -s string-validation-retry \
  'sh runs/string_validation/9_6_resume_1017.sh > runs/string_validation/9_6_resume_1017.log 2>&1; trial_status=$?; printf "%s\n" "$trial_status" > runs/string_validation/9_6_resume_1017.exit; exit "$trial_status"'
```

14:04 完成。恢复控制器和八个有效配置的退出码均为 0。固定输入指纹复核通过，全部配置重新核验 1,836 次更新、每轮 14,688 次曝光和 243,648 个监督 token、训练与各评估集有序指纹、逐题干预计划和五条件评估预算。八个有效配置总训练与原评估计时合计 1,458.650 秒。`runs/string_validation/9_6_string_validation.json` 已生成。末步优势主预测因 1008 的划分均值未达阈值而落空，上下文预测四对均通过。保留首次段错误和补跑日志。 [逐划分、逐训练顺序结果](TERMINAL_MECHANISM_RESULTS.md#公开字符串域的独立验证)

## 10. 1017 延长训练

历史逐题审计显示，1017 / 54617 在仅换第二步条件下净胜 98 题，其中 89 题来自两个追加后缀算子。窄组在这 89 题里有 86 道直接返回供给状态。另一原顺序 44617 的两臂均答对同算子的 202 题。延长对照的 [冻结设计](PILOT_DESIGNS.md#10-1017-的等预算延长训练对照) 及其快照 `runs/string_extension/10_1_locked_design.md` 在训练前写入。延长训练调用既有训练入口，新增中间检查点参数。原四轮训练脚本完整保存在 `runs/string_extension/10_1_prior_trainer.py`，以原 `9_6_inputs.sha256` 的哈希核验。原 JSON 和日志留在 `runs/string_validation/`。新清单 `runs/string_extension/10_1_inputs.sha256` 覆盖旧脚本快照、新入口、模型、种子配置和两份四轮基准结果。

2026-11-29 14:56（UTC+8）启动。独立 socket `ai_lab_terminal` 的 `string-extension` 会话 `$0`、窗格 `%0`，server PID `70474`，窗格 PID `70475`。server 独立挂在 PID 1 下。GPU 1 `GPU-ed99edec-59db-f094-1d4e-cb4f654f0880` 先窄后宽顺序执行。各产物以 `runs/string_extension/qwen_process_{6,12}_1017_54617` 为基名，追加 `.json`、`.log`、`.exit`。窄组已经写出第 1 轮日志，两组尚未结项。启动命令从项目根目录运行。

```sh
tmux -L ai_lab_terminal new-session -d -s string-extension \
  'sh experiments/10_1_run_string_extension.sh > runs/string_extension/10_1_controller.log 2>&1; trial_status=$?; printf "%s\n" "$trial_status" > runs/string_extension/10_1_controller.exit; exit "$trial_status"'
```

先查 `tmux -L ai_lab_terminal list-sessions`、`runs/string_extension/10_1_controller.log` 和退出码。训练完成后启动清单再次检查，汇总器核验两臂每轮 459 次更新及 14,688 次行曝光、三个干预检查点的有序数据和题对、每臂每点 1,940 次续写。需两臂 8 轮、预期产物及预算与指纹审计齐全，由 `experiments/10_2_summarize_string_extension.py` 写出 `runs/string_extension/10_2_string_extension.json`，再按冻结预测解释是否达到拟合与剩余差距阈值。

15:02 窄组退出，宽组在同卡启动。15:09 两臂和控制器均以 0 退出，训练与中间评估合计 736.539 秒。两臂各完成 3,672 次更新，四个标准评估检查点和三个干预检查点的逐题产物、训练和评估预算及指纹通过审计。两臂第四轮末答正确性和五条件输出均逐题复现。第八轮两臂已见题均达 100%，窄组精确漏后缀从 86 道降到 0。状态替换跟随率差从 +25.26 pp 降到 −1.03 pp，达到冻结的差距缩小条件。剩余差距触发条件不成立。全量自洽前缀的额外描述性分层保存在同一 `10_2_string_extension.json`，汇总器和摘要指纹位于 `runs/string_extension/10_2_analysis.sha256`。 [逐检查点结果](TERMINAL_MECHANISM_RESULTS.md#等预算延长训练)

## 11. 投稿材料与训练顺序复核

2026-12-01，用 `experiments/11_2_pack_reproduction.py` 打包现有论文证据和重建脚本。压缩包在 `runs/submission/coverage_reproduction.tar.gz`。使用 Linux x86-64、Python 3.12.3 的全新虚拟环境和 PyTorch 2.12.0 的 CPU 版安装冻结依赖，在临时目录解包。重建策略、数表、曝光审计、状态替换和主图。13 个数值 JSON 或 CSV 与原始结果逐字节匹配，标注策略文件另通过 `cmp`。CUDA 模型再训练使用固定公共模型修订和独立命令。 [复现说明](REPRODUCIBILITY.md) · [投稿前审读](SUBMISSION_REVIEW.md)

列表新增顺序遵循 [冻结设计](PILOT_DESIGNS.md#11-列表第二步修正的训练顺序复核)。输入清单为 `runs/coverage_orders/11_3_inputs.sha256`，预注册快照为同目录 `11_3_locked_design.md`。CPU 验证先以历史输出构造临时测试样例，确认汇总器能重建 5.11 和 1.63 pp，实际新顺序结果由训练作业另行产生。

18:13（UTC+8）后台启动 `coverage-orders` 会话。socket `ai_lab_terminal`，会话 ID `$0`，窗格 `%0`，server PID `184810`，窗格 PID `184811`。GPU 0 `GPU-11e3e573-d028-41f7-5f02-5d655db5971a` 顺跑 602 的顺序 54202、64202。GPU 1 `GPU-ed99edec-59db-f094-1d4e-cb4f654f0880` 顺跑 848 的 54448、64448。每顺序先窄后宽。各配置的基名为 `runs/coverage_orders/<order>/qwen_process_<width>_<split>`，写入 `.log`、`.json`、`.exit`。若首试以 139 退出且无 JSON，保留原日志和退出码并同参重试一次。启动命令从项目根目录运行。

```sh
tmux -L ai_lab_terminal new-session -d -s coverage-orders \
  'sh experiments/11_3_run_coverage_orders.sh /home/zihan/projects/gl_research/arxiv_innovation/.venv/bin/python > runs/coverage_orders/11_3_controller.log 2>&1; trial_status=$?; printf "%s\n" "$trial_status" > runs/coverage_orders/11_3_controller.exit; exit "$trial_status"'
```

接续先核对 `tmux -L ai_lab_terminal list-sessions`、控制日志、各配置日志和退出码。八个训练必须完结，预算、行指纹、原测试题和干预题对通过核验。控制器随后执行 `11_4_summarize_coverage_orders.py`，生成 `runs/coverage_orders/11_4_coverage_orders.json`。新结果按原判读规则加入英文稿，并更新复现包。若某一配置需要恢复，沿用该配置原 GPU 和训练顺序，放好失败日志后只补缺失配置。

截至 18:16，602 / 54202 和 848 / 54448 的两个窄组均写出第一轮日志并继续训练，已完成 0/8；其余六个配置由会话接续。server 的父进程为 PID 1，无附着客户端。最终稿与现有结果压缩包重新解包验证通过，主图 PNG 与原图像素一致。压缩包哈希和 CPU 复核日志位于 `runs/submission/coverage_reproduction.sha256` 和 `runs/submission/clean_cpu_rebuild.log`。

截至 18:20，两个窄组已正常退出并单独通过 2,160 次更新、训练与测试行、以及 892 和 894 个干预题对的核验。两个对应宽组在原卡继续训练，第二个顺序的四个配置排队。完成 2/8，尚无完整的新宽窄配对。

18:26 主机重启，原会话消失，没有控制器退出文件。两个窄组的结果仍通过所有审计。首个顺序的宽组虽记录 `done`，两个 JSON 和退出文件都是零字节。两次未完成的第二顺序窄组也无有效 JSON。原控制器日志保留。两份空 JSON、日志、退出文件和第二顺序留下的空日志归档于 `runs/coverage_orders/11_3_reboot_1826/`。已有稿件复现包和原始实验输入清单校验通过。

18:30 在原来的两张卡上补跑六个缺失或无效配置。GPU 0 依次执行 `54202/12`、`64202/6`、`64202/12`，GPU 1 依次执行 `54448/12`、`64448/6`、`64448/12`。每一配置完成后同步日志、退出文件、JSON 及其目录到磁盘。训练参数、审计、两个已通过的窄组产物和冻结设计沿用原值。会话使用 `ai_lab_terminal` socket 的 `coverage-orders-recovery`，会话 `$0`，窗格 `%0`，server PID `7274`，窗格 PID `7275`。启动命令如下。

```sh
tmux -L ai_lab_terminal new-session -d -s coverage-orders-recovery \
  'sh runs/coverage_orders/11_3_resume_after_reboot.sh /home/zihan/projects/gl_research/arxiv_innovation/.venv/bin/python > runs/coverage_orders/11_3_recovery.log 2>&1; trial_status=$?; printf "%s\n" "$trial_status" > runs/coverage_orders/11_3_recovery.exit; sync runs/coverage_orders/11_3_recovery.log runs/coverage_orders/11_3_recovery.exit runs/coverage_orders; exit "$trial_status"'
```

最终完成以 `11_3_recovery.exit`、八份有效产物及 `11_4_coverage_orders.json` 为准。

18:46 完成。恢复控制器及全部八个有效配置退出为 0，冻结输入指纹复核通过。两轮评估、每臂 2,160 次训练更新和固定干预题对均通过核对。八个有效配置的训练和标准评估计时合计 2,452.471 秒。四个新增配对四轮的缩小量为 3.46、4.23、0.41、0.47 pp，预设方向性标准通过。第 848 划分的效应幅度随顺序减小，按顺序保留记录。更新稿件与复现包，CPU 重建列表增加 `runs/coverage_orders/11_4_coverage_orders.json`。 [逐顺序结果](COVERAGE_RECHECK_RESULTS.md#同划分换训练顺序)

## 12. ICML 2027 复核运行

2026-12-01，CPU 重新加载只读 Gemma 分词器，核验 63 个不同单词元及历史权重、分词器 SHA-256。宽窄训练与保留题指纹在同模型内配对，三个列表划分的曝光和提示、监督词元预算见 [计划](ICML_2027_PLAN.md#审计判读和计算预算)。1143 的窄、宽有序训练散列为 `57d8e8a92f6e094bde787baaf40dae31d060692b9617f406e8386848f6125ca1` 和 `7a3da76be5064a13e58261a53b20ebe4a47bdb33f3b359ebbea81c64a5501852`。

19:17 从项目根目录启动。封存设计、CPU 预算和逐题数据指纹分别为 `runs/icml_replication/12_1_locked_plan.md`、`12_2_manifest.json` 和 `12_1_inputs.sha256`。Gemma 双更新试跑退出为 0，日志和 JSON 为 `12_1_gemma_smoke.*`。后台 tmux 使用 socket `ai_lab_terminal`、会话 `icml-replication`（`$0`）、窗格 `%0`。服务器 PID `12171` 的父进程为 PID 1，窗格 PID `12172`。启动命令如下。

```sh
tmux -L ai_lab_terminal new-session -d -s icml-replication \
  'CUDA_VISIBLE_DEVICES="" /home/zihan/projects/gl_research/arxiv_innovation/.venv/bin/python -B experiments/12_1_run_icml_replication.py > runs/icml_replication/12_1_controller.log 2>&1; trial_status=$?; printf "%s\n" "$trial_status" > runs/icml_replication/12_1_controller.exit; sync runs/icml_replication/12_1_controller.log runs/icml_replication/12_1_controller.exit runs/icml_replication; exit "$trial_status"'
```

| 阶段 | GPU 0 | GPU 1 |
|---|---|---|
| A | Gemma 602，顺序 `44202`、`54202` | Gemma 848，顺序 `44448`、`54448` |
| B | Qwen 1143，顺序 `44743`、`54743` | Gemma 1143，顺序 `44743`、`54743` |

每个生成配置对应 `runs/icml_replication/<model>_<split>_<order>/width_<6_or_12>_epochs_<4_or_8>.{json,log,exit}`。19:29 已审计 `gemma_602_44202` 和 `gemma_848_44448` 的宽窄两臂，`gemma_602_54202` 和 `gemma_848_54448` 的窄组正在运行。此时剩 12 个四轮配置。控制器先完成 A 和 B 的所有配置，再仅用已见拟合写入 `12_3_extension_selection.json`，按冻结顺序执行最多两个八轮配对。最终完成需要控制器退出为 0、全部选中配置及其逐题产物通过预算和指纹审计，并生成 `12_3_results.json`。

接续先用 `tmux -L ai_lab_terminal list-sessions`、`12_1_controller.log` 和 `12_1_controller.exit` 确认状态。若作业停在中途，保留原控制器日志和退出文件，检查失败原因后用同一入口和新的日志名恢复。脚本复用已审计配置并归档不完整产物。拟合延长选择落盘后再检查保留题结果。

19:35，`gemma_848_54448/width_12_epochs_4` 在建立 CUDA 张量时以 `TypeError: attribute name must be string, not 'str'` 提前退出，退出码 1，无 JSON。六个已完成的四轮配置通过审计。GPU 0 的 `gemma_602_54202/width_12_epochs_4` 仍运行，原控制器等待该臂结束。锁定输入指纹复核通过。先等 GPU 0 的活动配置正常退出，再用独立恢复日志重启原控制器入口。所有保留题比较仍等拟合延长选择落盘。

19:40:51，GPU 0 第四臂通过审计。原控制器退出为 1，累计七臂完成。19:41 在 `icml-replication-recovery` 用原入口和参数复试，`12_1_recovery.log` 和 `.exit` 记录同一异常在另一张量字段再次出现。首份失败被原控制器归档于 `gemma_848_54448/interrupted_20261201T114133_437223Z/`，复试同样在训练前退出。两卡分离的张量探针成功，尚无证据判定异常的底层原因。

技术修正仅调整 `as_tensor` 的四个状态与掩码字段，使用显式 NumPy 数据类型构造 CPU 张量后传入原 GPU。原 trainer 与指纹清单另存于 `12_1_pre_tensor_fix/`。原 trainer 的 SHA-256 为 `41fa21d3a31dc639be84761e108260bfbf754b0818b935c0b95d258d787acd16`，修正后为 `5329b1a69f2d2e4be3bc4934b34881394de243f06de1909b4b2929bea293b160`。两张卡分别对各自模型、列表划分及两种宽度执行 `12_1_tensor_equivalence_gpu*.log` 所记录的逐元素验证。每个模型、划分和宽度的六份张量数据均与原 CPU 路径的值、形状与类型完全相同。训练、评价、选择与统计逻辑沿用冻结设置，审核继续复用原七臂。

19:44，修正后的 GPU 1 同配方两更新试跑成功，见 `12_1_tensor_fix_smoke.*`。按冻结入口重建 `12_2_manifest.json`，与原文件逐字节相同。输入清单仅更新 trainer 一行，完整 SHA-256 检查通过。19:45 从项目根目录启动如下恢复命令。

```sh
tmux -L ai_lab_terminal new-session -d -s icml-replication-tensor-recovery \
  'CUDA_VISIBLE_DEVICES="" /home/zihan/projects/gl_research/arxiv_innovation/.venv/bin/python -B experiments/12_1_run_icml_replication.py > runs/icml_replication/12_1_recovery_tensor.log 2>&1; trial_status=$?; printf "%s\n" "$trial_status" > runs/icml_replication/12_1_recovery_tensor.exit; sync runs/icml_replication/12_1_recovery_tensor.log runs/icml_replication/12_1_recovery_tensor.exit runs/icml_replication; exit "$trial_status"'
```

会话 `$0`、窗格 `%0`，服务器 PID `16975` 由 PID 1 托管，窗格 PID `16976`，无附着客户端。恢复日志确认复用七个审计配置，第二份失败归档于 `gemma_848_54448/interrupted_20261201T114513_754146Z/`。截至 19:47，GPU 1 的进程 `17008` 已写入第一轮日志并继续运行。A 阶段还剩该臂，B 阶段八臂等待，原 GPU 分配不变。完成以 `12_1_recovery_tensor.exit` 为 0、各臂通过预算与指纹审计和 `12_3_results.json` 齐全为准。续接优先查恢复日志、退出文件和该会话。

19:51:14 A 阶段八臂全部通过审计，控制器进入 B。19:58:24 主机重启。旧会话消失，旧控制器日志保留，未写退出文件。A 八臂及 1143 两个模型 `44743` 顺序的窄组产物可读，原计划、训练器和数据指纹完整。1143 两个宽组仅留下未完成日志。19:59 以同一冻结入口恢复，启动命令如下。

```sh
tmux -L ai_lab_terminal new-session -d -s icml-replication-reboot-recovery \
  'CUDA_VISIBLE_DEVICES="" /home/zihan/projects/gl_research/arxiv_innovation/.venv/bin/python -B experiments/12_1_run_icml_replication.py > runs/icml_replication/12_1_recovery_reboot.log 2>&1; trial_status=$?; printf "%s\n" "$trial_status" > runs/icml_replication/12_1_recovery_reboot.exit; sync runs/icml_replication/12_1_recovery_reboot.log runs/icml_replication/12_1_recovery_reboot.exit runs/icml_replication; exit "$trial_status"'
```

会话 `$0`、窗格 `%0`，PID 1 托管服务器 `8304`，窗格 PID `8306`。控制器复用 10 个已经审计的配置。中断日志分别归档到 `qwen_1143_44743/interrupted_20261201T115952_963363Z/`、`gemma_1143_44743/interrupted_20261201T115952_963301Z/`。截至 20:00，GPU 0 的 Qwen 进程 `8358` 和 GPU 1 的 Gemma 进程 `8359` 已从 `44743` 宽组继续。四轮六臂剩余，之后仍按冻结的已见拟合规则挑选延长组。当前控制器验收状态用 `12_1_recovery_reboot.exit`，原始证据仍是预算指纹、逐题产物和 `12_3_results.json`。

20:01 安装并验证专用 CPU 环境 `runs/icml_submission/.venv_cpu/`，PyTorch `2.12.0+cpu`、Transformers `5.10.2`，`pip check` 通过。20:02 启动同一 socket 的 CPU 作业 `icml-supplement-verification`（会话 `$1`、窗格 `%1`、PID `8876`）。该作业等待训练窗格 `8306` 的成功退出文件后打包，并在空目录重建。命令从项目根目录执行。

```sh
tmux -L ai_lab_terminal new-session -d -s icml-supplement-verification \
  '(set -eu; trial_exit=runs/icml_replication/12_1_recovery_reboot.exit; printf "Waiting for audited training in pane PID 8306.\n"; while [ ! -s "$trial_exit" ] && kill -0 8306 2>/dev/null; do sleep 15; done; test "$(cat "$trial_exit")" = 0; sh experiments/13_4_verify_icml_supplement.sh "$PWD/runs/icml_submission/.venv_cpu/bin/python") > runs/icml_submission/13_4_verification.log 2>&1; trial_status=$?; printf "%s\n" "$trial_status" > runs/icml_submission/13_4_verification.exit; sync runs/icml_submission/13_4_verification.log runs/icml_submission/13_4_verification.exit runs/icml_submission; exit "$trial_status"'
```

复现验收需要 `13_4_verification.exit` 为 0、`icml_2027_supplement.zip` 存在，以及 `icml_2027_supplement.sha256` 校验通过。两份日志和输入目录保留。若重启打断，先核对训练控制器和成功退出文件，再从已有产物继续。 [复现说明](REPRODUCIBILITY.md#icml-submission-staging)

20:05，1143 的 `44743` 顺序两模型宽组已经完成并审计。累计四轮 12/16，`54743` 顺序的两张卡均从窄组接续。

20:09–20:11，两个模型 `54743` 窄组均通过审计，累计 14/16。Qwen 宽组首试在导入 PyTorch 的注册路径出现段错误，退出 139，归档在 `qwen_1143_54743/interrupted_20261201T120958_578992Z/`。同参第二次启动已进入训练。Gemma 宽组同步运行。框架、输入和预算不变。

20:17，全部 16 个四轮配置通过审计。只依据四轮已见题准确率，选择 Gemma 1143 / `44743` 双臂延长至八轮，宽臂为 90.12%。两臂于 20:27、20:37 依次通过审计，分别完成 4,320 次更新，四轮与八轮的测试题和干预题对一致。两套训练在第一、第四轮的原评估和条件修正逐题一致，第四轮五种干预的预测也完全一致。18 个成功运行在 trainer 内累计计时 1.827 GPU 小时，另有保留的启动失败和中断日志。训练控制器退出码为 0，最终再次通过完整输入指纹检查。 [结果](COVERAGE_RECHECK_RESULTS.md#icml-2027-的跨检查点与新保留输入复核)

20:38，CPU 复现作业退出为 0，历史 14 份汇总、标注策略、主图 PNG 和新增复核 JSON 从新解包目录重建并逐字节通过。`icml_2027_supplement.zip` 含 203 项，大小为 4,101,588 字节，压缩数据及 SHA-256 检查通过。 [复现与校验](REPRODUCIBILITY.md#icml-submission-staging)

### Gemma 848 八轮事后诊断

2026-12-02 11:25（北京时间），根据四轮结果另行登记诊断。启动前保存设计和启动命令的 SHA-256。Gemma 848 / `44448` 从冻结检查点复跑八轮，窄臂用 GPU 0、宽臂用原 GPU 1。使用 Python 3.12.3、PyTorch 2.12.0+cu130、Transformers 5.10.2、NumPy 2.4.6。`ai_lab_terminal` socket 的 `gemma-848-extension` 会话通过 `sh runs/icml_replication/12_4_gemma_848_launch.sh` 调用阶段 12 的 `train_width`，传入对应宽度和 `epochs=8`。每臂生成原配对目录下独立的 `width_<6_or_12>_epochs_8.{json,log,exit}`。控制器日志和状态为 `12_4_gemma_848_controller.{log,exit}`。主阶段的选择文件和结果 JSON 保留。 [诊断设计](PILOT_DESIGNS.md#gemma-848-八轮事后诊断)

11:36 控制器退出为 0，两臂各完成 4,320 次更新，训练器累计计时 1,243.550 秒（0.345 GPU 小时）。训练输入及设计指纹和主阶段两份 JSON 的 SHA-256 再次匹配。同一对的第一、第四轮标准评估和修正结果逐题一致，第四轮五种状态替换预测全部一致。CPU 汇总可从项目根目录使用以下命令生成。输出路径为 `runs/icml_replication/12_4_gemma_848_results.json`。 [诊断结果](COVERAGE_RECHECK_RESULTS.md#gemma-848-八轮事后诊断)

```sh
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  runs/icml_submission/.venv_cpu/bin/python -B experiments/12_4_summarize_gemma_848.py
```

### 模拟审稿后的 CPU 修订复算

2026-12-02（北京时间），用本地 Python 3.12.3 和 NumPy 2.4.6 复算 16 臂第四轮逐题记录，并核查 Gemma 848/44448 两臂八轮存档中的第 4、8 轮评价。预设主终点为原四轮修正对比 $R$。新增的算子分层、固定题集和多重集剔除均为事后分析。数据生成种子为 602、848、1143，程序偏移分别为 0、3、0。复用 10,000 次程序级配对抽样，种子为 85200 加划分种子。每次抽样的分母为该次抽样实际保留的题数。

```sh
sha256sum -c runs/icml_revision/14_1_inputs.sha256
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  runs/icml_submission/.venv_cpu/bin/python -B experiments/14_1_analyze_icml_revision.py
runs/icml_submission/.venv_cpu/bin/python -B experiments/14_2_render_icml_revision_tables.py
```

本轮输入清单覆盖冻结 manifest、主结果汇总、16 份四轮 JSON 与两份 Gemma 848 八轮 JSON。脚本验证训练和测试行指纹、固定未见题行顺序、各分层净胜数加和与逐题修正净救回恒等式。602、848、1143 的固定未见题数分别为 4,314、5,164、4,375。修订汇总内记录各划分固定未见有序题行的 SHA-256 以及 Gemma 已见检查的有序题行 SHA-256。 [输入清单](../runs/icml_revision/14_1_inputs.sha256) · [结果](COVERAGE_RECHECK_RESULTS.md#模拟审稿后的第二步逐题复算) · [表格 LaTeX](../runs/icml_revision/revision_tables.tex)

Gemma 初始检查点存在。项目运行目录只有评价、日志和退出码，训练脚本没有保存模型权重。若获作者授权，全轨道拟合需在同配方双臂复跑时于第 4、8 轮提取评价。每轮两臂合计新增 20,736 条已见题末答生成，两轮共 41,472 条。原双臂复跑用约 0.35 GPU 小时，两卡并行墙钟约 11 分钟，额外评价耗时未实测。本轮未发起训练。

### Gemma 848 全训练多重集的 GPU 复跑

2026-12-02 23:12（北京时间），经作者批准，在原设备上启动 `gemma-848-training-fit`。使用原 CUDA 环境、Gemma 起始检查点、划分 848 偏移 3 和乱序种子 44448。复用冻结训练器，在运行副本上应用 `14_3_gemma_848_training_orbits.patch`，只在第 4、8 轮额外评分。每个多重集使用相同的自由轨迹生成、批大小和 padding。原检查的 1,296 题分组直接使用同轮原评估结果。两臂共享轨道比较用相同的题行顺序。 [复跑设计](PILOT_DESIGNS.md#gemma-848-全训练多重集拟合核查)

```sh
sh experiments/14_4_run_gemma_848_training_fit.sh \
  /home/zihan/projects/gl_research/arxiv_innovation/.venv/bin/python \
  runs/icml_revision/gemma_848_fit/attempt_1
```

上面是启动时的命令。重新复跑需向它传入新的输出目录。原冻结清单与主结果哈希在启动时全部通过。运行目录 `inputs.sha256` 记录原始及补丁后的训练器、评估补丁与对应历史八轮 JSON 指纹。控制器与两臂分别保存日志和退出码。 [启动日志](../runs/icml_revision/gemma_848_fit/controller.log) · [输入指纹](../runs/icml_revision/gemma_848_fit/attempt_1/inputs.sha256)

23:24 前两臂完成，退出码均为 0。实测计时合计 1,328.305 秒（0.369 GPU 小时），其中新增拟合评估约 85.3 GPU 秒。审核使用存档逐字段复现原一、四、八轮评估，包含原训练抽查和保留题、逐步修正、替换预测。汇总验证了共享轨道跨臂题行一致、全部新增逐题结果的长度及有序行指纹。冻结主结果和原八轮输入 SHA-256 校验全部通过。 [两臂逐题与退出状态](../runs/icml_revision/gemma_848_fit/attempt_1/) · [拟合汇总](../runs/icml_revision/gemma_848_fit/14_5_training_fit_results.json)
