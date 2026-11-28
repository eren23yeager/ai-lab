# 资源审计

审计于 2026-11-28，中国标准时间。工作目录在服务器 Quant-Beta 的用户目录中。目录原为空，已初始化独立 Git 仓库，基线为 `427bed1`。

| 资源 | 实测 | 对研究设计的影响 |
|---|---|---|
| GPU | 两张 GeForce RTX 5090，各 32,607 MiB，SM 12.0，功率上限 400 W。启动前两卡利用率 0%，仅图形会话占少量显存 | 单卡适合独立训练、低秩微调和小模型推理。配对种子已在双卡独立并行 |
| 互连 | `nvidia-smi topo -m` 为 NODE，P2P read 为 CNS。PyTorch `can_device_access_peer` 返回 False。训练采样时两卡分别为 PCIe 3.0 ×16、×4 | 双卡主要用于参数、数据和种子扫描。两卡总显存不可视为单卡容量。尚未测集合通信或持续训练吞吐 |
| CPU 与内存 | Intel Core Ultra 9 285K，24 个逻辑 CPU。249 GiB RAM，审计时可用 243 GiB，另有 8 GiB swap | 可在 CPU 执行统计重复试验、流式 Parquet 扫描和反事实回放 |
| 存储 | 系统 NVMe 检查时余 928 GiB。共享 `/mnt/data` 磁盘余 5.6 TiB | 本轮只在项目内写入原始公开输入、缓存和结果。科研原有数据原位保留 |
| 软件 | Ubuntu 24.04.3，GPU 驱动 580.178.04，本地 CUDA toolkit 12.8。系统 Python 3.12.3 本身无 PyTorch 和常用科学包 | 只读复用本机已有环境。实际 GPU 实验用 PyTorch 2.12.0+cu130、Transformers 5.10.2、NumPy 2.4.6、SciPy 1.17.1；CPU 回放用 DuckDB 1.4.1 |
| GPU 执行验证 | PyTorch 识别两张 SM 12.0，两卡都执行了 4096×4096 的 BF16 矩阵乘法及 Transformer 前向和反向。各自能加载本地 Qwen3 与 Gemma tokenizer | CUDA 运行路径可以开展同期复现，未对共享权重做完整推理测速 |
| 外网 | 服务器直接访问 arXiv、OpenReview、Hugging Face、PyTorch wheel 索引及公开 Git 内容。实测两份 Parquet 约 264 MiB 下载成功 | 支持无付费的论文检索、公开数据回放和本地权重替换。网络检查时点有限 |

## 已有科研资产

- `/mnt/data/models` 约 281 GiB。看到 Qwen3-8B、Gemma 3 系列、Gemma 4 E4B/12B、gpt-oss-20b、ModernBERT、Jina 及 Qwen3 embedding 等目录。部分含量化版本。可用于双模型复现和语义匹配。共享权重仅核对文件、配置和部分 tokenizer，具体 checkpoint 来源、授权条款及完整性需在采用时确认。
- 用户目录有约 4.9 GiB 的 arXiv 元数据快照，文件时间为 2026-05-07。它适合历史语料、时间快照和文献图构建。11 月检索使用实时 arXiv 与会议源。另见专利数据、学术网络数据和现有量化实验资产，分别约 78 GiB、1.5 GiB 和 17 GiB 的目录量级。本轮未将它们用于实证，来源和可公开再分发范围尚未系统核验。
- 共享磁盘有约 3.3 TiB MERRA-2 归档。已确认目录存在。未来可用于有明确科学问题的时序实验。部分共享项目目录无访问权限，本轮审计止于可读的顶层资源。
- 本机既有项目涉及量化预测、学术语料、竞赛和推荐。资源目录与环境均以只读方式查看。原有数据和权重从未复制到项目仓库。

## 新增公开数据

- Criteo Attribution，前两个时间相邻的 Parquet 分片合计 570 万曝光，已保存到 `data/raw/`。原数据卡标为 CC BY-NC-SA 4.0。输入哈希、版本、处理逻辑及结果见实验记录。 [原发布页](https://ailab.criteo.com/criteo-attribution-modeling-bidding-dataset/) · [数据卡](https://huggingface.co/datasets/criteo/criteo-attribution-dataset)
- Criteo Banner Filling 为独立数据。官方小样本可下载，已核对 412 次曝光、1–6 个槽位、25 次点击和联合日志概率。概率范围约为 \(8.0\times10^{-10}\) 至 0.9996。全量约 35 GB 压缩，并对历史非点击日志按 10% 保留。 [原发布页和格式说明](https://www.cs.cornell.edu/~adith/Criteo/)
- NetEaseCrowd 公共数据卡记录工人完成时间及离线参考真值。可研究真实反馈时钟和受控审核，但历史上独立真值的可用时点还需要外部依据。 [数据卡](https://huggingface.co/datasets/liuhyuu/NetEaseCrowd)
