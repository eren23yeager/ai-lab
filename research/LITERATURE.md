# 文献记录

检索截止于 2026-11-28。当日通过 web search 查找相关工作，再回查 arXiv 原文、OpenReview 和 PMLR。服务器直接查询 arXiv Atom，核对 28 项题名、作者和首次发布日期。另扫描 arXiv `cs.LG`、`cs.CL` 和 `stat.ML` 的 11 月最新条目，接口此次返回的最新提交日为 11 月 25 日。对最接近的工作检查方法假设、实证设置和程序可行性。覆盖是一轮开放式、新颖性导向的搜索，正式立项还需要针对最终命题追踪前引和后引。

主要检索表达包含 `"pairwise marginals" "compositional generalization"`、`"orthogonal arrays" transformer "compositional generalization"`、`"higher-order interactions" "compositional generalization" train test distribution`、`"hypergraph" "compositional generalization" training data coverage`、`outcome dependent delay risk monitoring changing delay distribution audit sequential`、`prediction powered risk monitoring delayed labels change detection`、`"slate" "partial identification" off policy evaluation`、`adaptive logging design combinatorial intervention exposure marginals`。最新性搜索限定 2026 年 11 月并优先原论文。会议信息以正式 proceedings 或已公开决定为准，其余注明预印本。

## 训练数据组合结构

| 原始工作 | 对选题的约束 |
|---|---|
| Huang 等，2026-11-14，Understanding the Role of Reasoning Data in Pretraining | 给出原子数据与多步轨迹配比的实验和理论，§3.1 从可用原子关系均匀抽链。当前切口固定原子和轨迹预算，干预高阶共现。 [原文](https://arxiv.org/html/2611.19042) |
| Pruthi 等，2026-11-10，Evaluating Compositional Generalization in Transformers | 检查等价组合导致的泛化高估，附录 A.10 干预单位置或相邻对分布。当前两臂匹配所有三对的精确联合频数，并共用测试集。 [原文](https://arxiv.org/html/2611.13498) |
| Wang 等，2026-07 首发、2026-10 修订，Diagnosing Compositional Generalization in Sequential Robot Tasks | 用正交阵列控制机器人三步顺序任务的两两覆盖，同预算比较，亦讨论高阶依赖。匹配 pairwise coverage 的思想已有直接先例。 [原文](https://arxiv.org/html/2607.29687) |
| Irreducible Supervision Enables Compositional Generalization in Post-Training，NeurIPS 2026 | 用结构或观测不可约性改写 DSL 监督，跨 Qwen 和 Llama 检查新组合。排除了将「监督结构影响泛化」本身视作贡献。 [OpenReview](https://openreview.net/forum?id=oQZ7gy7rrG) |
| Redhardt 等，NeurIPS 2025，Scaling can lead to compositional generalization | 直接改变 hyperteacher 的训练支持，分析覆盖连通性和模型规模，§4 与附录 A.1 说明支持结构研究已有成熟先例。当前两臂均满足其连通条件，精确固定两两频数，任务是可执行顺序组合。 [论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/5047b64366bc0dbf5047de85f1e0c7be-Abstract-Conference.html) |
| Lippl 与 Stachenfeld，ICLR 2025，When does compositional structure yield compositional generalization? | 固定组合表示的 kernel 理论已提出数据结构导致的 shortcut bias 和 memorization leak。为当前高阶分布效应的强机制比较。 [论文](https://proceedings.iclr.cc/paper_files/paper/2025/hash/572a6f16ec44f794fb3e0f8a310acbc6-Abstract-Conference.html) |
| Keysers 等，ICLR 2020，Measuring Compositional Generalization | 保持 atom divergence 低并提高 compound divergence。组合分割和原子覆盖均有成熟先例。 [原文](https://arxiv.org/abs/1912.09713) |
| Ramesh 等，ICML 2024，Compositional Capabilities of Autoregressive Transformers | 用随机可逆映射和直接、逐步预测的受控世界。为同任务直接复现和架构变化的主要基线。 [PMLR](https://proceedings.mlr.press/v235/ramesh24a.html) |
| Chang 等，Characterizing Pattern Matching and Its Limits on Compositional Task Structures，2026-03 修订 | 功能等价、路径歧义、样本复杂度和逐步监督是重要机制基线。 [原文](https://arxiv.org/html/2505.20278) |
| Kong 等，2026-06，From Reasoning Traces to Reusable Modules | 原子覆盖和新组合冲击已进入 SFT、RL 研究。后续语言验证应比较这类配方。 [原文](https://arxiv.org/abs/2606.18089) |

## 风险辨识与标签到达

| 原始工作 | 对选题的约束 |
|---|---|
| Prati 与 Faria，2026-11-16，A Temporal Algebraic Framework for Data Stream Evaluation Under Delayed Labels and Distribution Shifts | §4 与 §6.4 用预测概率处理在途标签，讨论类依赖延迟的代理与选择偏差。本文候选的目标是风险漂移与反馈时钟漂移的可区分性。 [原文](https://arxiv.org/html/2611.21914v1) |
| Wang 与 Simeone，2026-11-12，Capacity-Constrained Delayed Feedback for Online Conformal Risk Control | 有界或随机延迟下，从有限追踪中建立长期风险控制。目标是风险控制与追踪容量。 [原文](https://arxiv.org/html/2611.17059) |
| Gaikwad，2026-10-13，Delay Complexity Dimension | 将标签依赖等待及删失视作信息并研究主动加速请求。首创权不能落在读延迟或向待返队列请求标签。 [原文](https://arxiv.org/html/2610.18935v1) |
| Zhang 等，ICML 2026，Prediction-Powered Risk Monitoring | 用模型代理与少量真标签构造时序有效的风险下界。审核与无标签信息的强比较。 [PMLR](https://proceedings.mlr.press/v306/zhang26g.html) |
| Drift-to-Action Controllers，2026-03-09 | 已用固定窗口的分配和置信序列做主动风险判断，附录也讨论不放回和反馈等待。当前窗口内随机审核应视作相关基线。 [原文](https://arxiv.org/html/2603.08578) |
| El Halabi 与 Brandt，2026-09，Adaptive Conformal Inference Under Delayed Feedback | 固定时间延迟下的覆盖分析及 delay-to-memory 诊断。 [原文](https://arxiv.org/abs/2609.07251) |
| Chen 等，2026，AI-Generated Measurements for Identification and Inference with Missing Data | 静态 MNAR 和弱影子变量的锐利界及敏感性分析，限制部分辨识的创新主张。 [原文](https://arxiv.org/abs/2602.16061) |
| Tejera Vicente 等，2026-11-23，MTL-MHOL | 延迟和稀疏转化预测的近期工业对标。 [原文](https://arxiv.org/abs/2611.30648) |

## 局部联合曝光与列表 OPE

| 原始工作 | 对选题的约束 |
|---|---|
| Douglas 等，2026，Logging Policy Design for Off-Policy Evaluation | 已讨论按目标策略调采样分布来兼顾奖励与覆盖。需限定于局部换位与逐槽曝光约束下的策略差。 [原文](https://arxiv.org/abs/2605.15108) |
| Loomba 与 Eckles，2026-09，Off-policy causal estimation in networks | 有干扰条件下的频谱截断和尖锐遗漏偏差界。不可把低阶近似与残差界作为泛化首创。 [原文](https://arxiv.org/abs/2609.02756) |
| Iguchi 与 Kishimoto，2026-08，Adaptive Doubly Robust Off-Policy Evaluation for Ranking Policies | 利用浏览行为结构和 DR 调节偏差方差。 [原文](https://arxiv.org/abs/2608.29600) |
| Tanaka 等，ICLR 2026，Off-Policy Evaluation for Ranking Policies under Deterministic Logging Policies | 利用点击结构处理排序日志缺乏探索的问题。 [原文](https://arxiv.org/abs/2603.21485) |
| Kiyohara 等，WWW 2024，Off-Policy Evaluation of Slate Bandit Policies via Optimizing Abstraction | 用抽象控制列表 OPE 的偏差方差。 [原文](https://arxiv.org/abs/2402.02171) |
| Khan 等，ICML 2024，Off-policy Evaluation Beyond Overlap | 利用平滑假设给出缺乏重叠时的锐利部分辨识。 [PMLR](https://proceedings.mlr.press/v235/khan24b.html) |
| Swaminathan 等，NeurIPS 2017，Off-policy Evaluation for Slate Recommendation | 伪逆估计器和可加型反事实奖励结构。 [论文](https://proceedings.neurips.cc/paper/2017/hash/5352696a9ca3397beb79f116f3a33991-Abstract.html) |

## 其余扫描及降级理由

- 等价改写与推理时投票。Tahmasebi 和 Weber §5 已做群变换、逆映射和不变错误放大。Althoubi 已研究错误答案碰撞和加权投票。仅重复做 prompt 多样性或相同错误率统计容易撞题。 [Test-Time Symmetrization，2026-11-18](https://arxiv.org/html/2611.24032) · [Reasoning Concentrates Errors，2026-09](https://arxiv.org/abs/2609.32035)
- 时序基础模型。Bai 对干预与关联做等价 SCM 和真实随机执行器测试，Pan 等已提出协变量新颖性评估。剩余预算内主动干预值得单独检验，但本轮没有专门先导。 [Bai，2026-10](https://arxiv.org/abs/2610.31869) · [CovNovBench，2026-11-25](https://arxiv.org/abs/2611.33732)
- 表格基础模型。CALD 覆盖有害漂移预警，WeightedPFN 覆盖协变量权重，Weckstein 等已研究用 PFN 作为因果 nuisance。在没有新的可作用机制或可估计的反事实下不优先。 [CALD，2026-11-25](https://arxiv.org/abs/2611.34767) · [WeightedPFN，2026-11-22](https://arxiv.org/abs/2611.29789) · [Weckstein 等，2026-11](https://arxiv.org/abs/2611.11381)
- 推理效率与评测。early exit 的部署流量异质性和 token fidelity 局限已有实证，推理配置变化下 conformal 分数分布失配已有研究。尚无超出近邻且双卡可快速验证的机制假设。 [Inference Depth，2026-09](https://arxiv.org/abs/2609.14144) · [Inference-Time Model Shift，2026-10](https://arxiv.org/abs/2610.28937) · [Routeability，2026-11-25](https://arxiv.org/abs/2611.34825)
- 生成与训练效率。SubFlow 已将单步生成模式缺失定位到子模式平均，并做干预。Latent Feedback 近期比较了循环与开放语言模型的样本和计算效率。两条可做模型机制研究，但此次未找到比前三项更有区分力的干预。 [SubFlow，2026-04](https://arxiv.org/abs/2604.12273) · [Latent Feedback，2026-11-16](https://arxiv.org/abs/2611.20404)

## 方向一深入阶段的增补

- 直接监督与显式步骤。Ramesh 等在随机训练支持上比较直接与分步预测，附录解释原子覆盖与额外计算。Shih 等已研究可执行状态寄存器，§4 做反事实编辑。当前删去训练 token 和有效标签计数的差异，精确匹配支持的低阶频数来估计交互。 [Ramesh §4.3](https://arxiv.org/html/2311.12997#S4.SS3) · [Shih §4](https://arxiv.org/html/2606.29522#S4)
- 模块可解和模型利用。Redhardt 的连通性允许两个训练程序只共享同位置的一个值。本项目在改变同上下文对比图时匹配了全部两两组合。Lippl 与 Stachenfeld 的固定表示核构成输入结构捷径的强对照。Tang 等已实证组合模型可通过 token remapping，不透明的神经实现仍需反事实测量。 [Redhardt A.1](https://arxiv.org/html/2507.07207#A1.SS1) · [Lippl–Stachenfeld §4.2](https://arxiv.org/html/2405.16391#S4.SS2) · [Tang 等](https://doi.org/10.1371/journal.pone.0340088)
- 代数模型。群同步有成熟的相对变换和连通性工具。Duncan 与 Kileel 的高阶问题研究超边上的局部 quotient 测量。Zhang 与 Li 的群状态追踪已发现 coset/quotient 捷径，其定理使用 i.i.d. 全群输入。本项目的三轴设计用顺序乘积与固定的高阶共现做控制。 [Higher-order group synchronization](https://doi.org/10.1007/s40687-026-00627-w) · [Tracking States or Tracking Cosets?](https://arxiv.org/abs/2609.29951)
- 中间监督与数据效率。Rajaraman 等已证明可查询中间状态的课程具有样本复杂度优势。选择性过程监督也有现成研究，单独最大化覆盖不能构成发表贡献。 [Learning to Reason with Curriculum II](https://arxiv.org/abs/2606.27721) · [代表性过程监督](https://arxiv.org/abs/2603.17815)
- 外部任务。Pruthi 的可执行多类操作提供签名去重对照。Rahmani 的 Composition Zoo 覆盖 list、integer 和 string，可用于检验不可逆操作或跨数据类型的执行机制。 [Pruthi](https://arxiv.org/html/2611.13498) · [Pruthi 代码](https://github.com/KDL-umass/compositional-generalization-transformers) · [Composition Zoo](https://arxiv.org/html/2602.07672#S3.SS2)

## 不可逆程序与等推理预算阶段

- Sesodia 等的 NeurIPS 2026 论文比较循环模型的有效深度与监督，并用不同置换的捐赠样本做激活交换。该条件成功的运行很少，是当前连续反馈跨末算子实验的直接反证近邻。 [Inside the Loop §5](https://arxiv.org/html/2610.24135#S5)
- Fan 等的 LOTUS 用真实 CoT token 监督循环 Transformer 的潜变量，支持连续状态达到显式推理准确率。当前项目关心匹配所有低阶数据频数后，反馈如何改变对三阶训练支持的依赖。 [LOTUS §3.3](https://arxiv.org/html/2606.31779#S3.SS3)
- Zhou 等用同后续动作比较原始隐藏状态跨前缀接续，也观察到训练完的向量在新设置下并不总能直接用。SCIT 比较隐向量与注意力缓存，指出有些任务的状态分散于多个位置。状态交换因此需要指定交换的载荷和接收过程。 [Zhou 等 §4–5](https://arxiv.org/html/2610.19768#S4) · [SCIT §5.1](https://arxiv.org/html/2608.27265#S5.SS1)
- Hidden APIs 通过事后选择操作检验可组成的内部接口。Jin 等区分了自然准确率与反事实响应性。这里要求同一自生成载荷支持接收者的多种不同末算子，并通过配对数据支持与训练监督研究其条件。 [Hidden APIs §3](https://arxiv.org/html/2607.27617#S3) · [Jin 等](https://arxiv.org/html/2607.06648#S3)
- 输入对齐的网格状态重入已有非常相近的在审结果。该方向对离散接口的独特作用已有先例。本项目实验在等预算下观察到连续与离散接口都有效，主张应聚焦可复用状态与高阶支持的交互。 [Input-Aligned Grid-State Handoffs，在审](https://openreview.net/forum?id=ckZROrrI4T)

## 公开字符串操作与开源模型

- Yuan 等在 ICLR 2026 用函数组合验证原子技能迁移，并比较 RFT 与 RL。其公共 Python 实现是本轮操作的来源。本项目用不同的语义去重切分和数据支持，在 SFT 中对齐序列与计算，并单独控制中间标签。 [论文](https://openreview.net/forum?id=jt7oCtYqHE) · [固定源代码](https://github.com/PRIME-RL/RL-Compositionality/blob/dd9cd6608fa7dd9bd7ad59b9c98f6b07e24cafbd/examples/data_preprocess/string_data.py)
- Rahmani 在程序世界模型上使用同一字符串操作库。§3.2 报告字符串随复合深度的下降，§3.3 做等价程序分解，§3.4 检查分词不连续。当前字符精确匹配和固定字符 token 框架用来控制输出分词开销。 [Debugging Code World Models](https://arxiv.org/html/2602.07672#S3.SS2)

## 固定测试集下的输入覆盖与训练预算

- Zhou、Jiang 与 Bansal 已在 SCAN、COGS 等任务中将数据多样性和重复频率视为组合泛化的关键因素。Gupta 等也已经在程序覆盖和局部结构上给出样本效率证据。因此，用同预算的多样样本替换重复样本所产生的收益本身不构成新颖性。当前实验只改变原始字符串的多重集覆盖，固定训练和测试的组合，并直接测量未见入参上的中间状态生成。 [Zhou 等，EMNLP 2023](https://aclanthology.org/2023.emnlp-main.898/) · [Gupta 等，Findings of EMNLP 2022](https://aclanthology.org/2022.findings-emnlp.365/)
- Ramesh 等 §4.3 已比较真实步骤与直接预测；附录 C.3.1 提供组合样本复杂度解释并讨论直接训练的优化障碍。Kong 等在附录 J 将覆盖效应延伸到更长的训练，但比较的是不同 RL 数据配方。当前固定预算下的 SFT 过程收益与两者接近。还需要跨算子域复现输入变化、真实状态生成和末步执行的差异。 [Ramesh 等 §4.3 与 C.3.1](https://arxiv.org/html/2311.12997#A3.SS3.SSS1) · [Kong 等，附录 J](https://arxiv.org/html/2606.18089#A10)
- Detkov 与 Thomson 报告在 monoid world 中，用完整动作路径和最终状态进行训练，比以原始中间状态为条件的下一步预测更能外推出逆元与交换律约束。该比较改变了是否直接看到整条路径，评估的是由全局约束推得的未见单步转移。它给后续跨域验证提供了强反向假设。 [Detkov 与 Thomson，预印本 §2–3](https://arxiv.org/html/2609.34058#S2)

## 整数列表上的逐步修正

- Shi 等的 ExeDec 在 DeepCoder 和 RobustFill 中预测执行子目标，再据此合成子程序。其公开评测包含新操作组合和不同操作顺序。当前任务为给定程序预测执行结果，固定训练程序及测试题，单独干预输入覆盖，并在同一模型、同一题上逐步给出真状态。两类任务共享公开算子语义。 [ExeDec，ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/file/c43b2989b1ba055aa713a4abbe4a8b05-Paper-Conference.pdf) · [DeepCoder 固定实现](https://github.com/google-research/google-research/blob/215d34f3e54ac2151a866002fdbe6243a6a04631/latent_programmer/tasks/deepcoder/deepcoder_dsl.py)

## 从推理干预到标注分配

- Lanham 等通过插入错误或改写已生成的推理文本测量答案对公开轨迹的依赖。我们的修正诊断则给确定的真状态，并单独用等预算重新训练检验诊断指标的样本外决策价值。干预文本和测量后续输出已有先例。 [Lanham 等](https://arxiv.org/abs/2307.13702)
- Lightman 等和 Duan 等已用主动学习选择过程奖励模型的标注数据，后者以不确定性筛选。Setlur 等以成功概率的变化构造逐步奖励。当前实验考察供执行模型 SFT 直接预测的真实状态标签，且在同一题内选择步骤。定位方法贡献时需要同时区分标注对象、训练目标和分配信号。 [Lightman 等，ICLR 2024](https://arxiv.org/abs/2305.20050) · [ActPRM](https://arxiv.org/abs/2504.10559) · [Rewarding Progress](https://arxiv.org/abs/2410.08146)

## 2026-12-01 投稿前近邻核查

本次为定向核查。检索组合泛化、输入多样性、中间状态和反事实干预，随后查看出版社或 arXiv 作者版。Hugging Face 的论文检索接口未返回工具，使用网页检索定位原始来源。针对 2026 年 11 月的窄检索未返回进一步结果，结论以以下已核实来源为限。

- Zhou、Jiang 与 Bansal 已将数据多样性与降低重复频次作为两个解释。本文的新增证据是固定训练程序和共同测试集，在两个输入支持上直接比较供给真中间状态前后的覆盖差。 [正式论文](https://aclanthology.org/2023.emnlp-main.898/)
- Pruthi 等系统地改变模块上下文覆盖，并显示端到端函数等价会抬高泛化估计。本文沿用了语义等价审计来控制划分，并在相同训练程序支持下只扩展原始输入支持。 [arXiv v2](https://arxiv.org/abs/2611.13498v2)
- Shih 等用激活编辑检验后续算子是否读内部状态寄存器。本文的替换发生在外部可见的状态 token，结论针对模型在给定前缀下的行为。 [arXiv v2](https://arxiv.org/abs/2606.29522v2)
- Kong 等比较 SFT 与 RL 的模块覆盖、发现和重用。本文的宽窄比较位于同一 SFT 接口，关注中间状态生成差异和给定状态后的剩余差异。 [ICML 2026 正式论文](https://proceedings.mlr.press/v306/kong26c.html)

### ICML 匿名稿的近邻核对

- Dziri 等 §3.2.3 根据模型生成的计算图比较单步运算错误、传播错误和恢复错误。本文提供由参考算子确定的状态，再比较同一测试题在供给状态前后的宽窄差。 [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/deb3c28192f979302c157cb653c15e90-Abstract-Conference.html) · [计算图分析](https://arxiv.org/html/2305.18654#S3.SS2.SSS3)
- Chang 等用在已见上下文中表现相同的输入片段定义函数等价证据，并分析由此可达的测试输入。本文的精确转移审计记录操作及其完整入参，相关片段和函数规律仍可能解释两组都未见的题。 [arXiv v3](https://arxiv.org/html/2505.20278v3#S3)
- Ma 与 Anand 在给输入输出例子合成程序的任务中改变训练数据的不可约程度。本文给定程序，固定其训练集合，改变原始输入支持并核验每个状态和末答。 [arXiv](https://arxiv.org/abs/2611.38365)

### ICML 第 6 节新增引用核查

2026-12-02，核对 12 篇原文中的对应方法或结果，并核对出版记录。新增条目均在匿名稿第 6 节引用。

- 组合泛化基准与覆盖。SCAN 与 COGS 构造未见的命令或语法组合，CFQ 控制原子差异并改变组合差异，长度外推检验更长实例。 [SCAN](https://proceedings.mlr.press/v80/lake18a.html) · [COGS](https://aclanthology.org/2020.emnlp-main.731/) · [CFQ](https://arxiv.org/abs/1912.09713) · [长度外推](https://proceedings.neurips.cc/paper_files/paper/2022/hash/fb7451e43f9c1c35b774bcfad7a5714b-Abstract-Conference.html)
- 中间状态与干预。Scratchpads 和 CoT 提供可见中间输出，提示偏差实验揭示解释的忠实度局限，互换干预则检验模型内部表征。 [Scratchpads](https://arxiv.org/abs/2112.00114) · [CoT prompting](https://arxiv.org/abs/2201.11903) · [Turpin 等](https://arxiv.org/abs/2305.04388) · [Geiger 等](https://arxiv.org/abs/2106.02997)
- 过程监督与步骤级评估。Uesato 等和 Lightman 等比较过程与结果反馈，Math-Shepherd 自动构造逐步监督，ProcessBench 评估定位首个错误步骤。 [Uesato 等](https://arxiv.org/abs/2211.14275) · [Lightman 等](https://arxiv.org/abs/2305.20050) · [Math-Shepherd](https://aclanthology.org/2024.acl-long.510/) · [ProcessBench](https://aclanthology.org/2025.acl-long.50/)
