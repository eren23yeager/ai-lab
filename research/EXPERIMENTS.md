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
