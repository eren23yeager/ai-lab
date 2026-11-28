# 项目状态

更新于 2026-11-28。主线为**训练覆盖、真实过程监督与可复用的中间状态如何共同影响组合泛化**。

- [公开字符串操作上的 Gemma 外推验证](research/OPEN_MODEL_RESULTS.md)。两个广输入划分中，真实过程监督在双重未见测试提高 19.22–36.88 pp。给出正确前缀后末步约 94%，状态移植支持模型能对替换状态执行自己的末操作。覆盖排序随输入世界改变。
- [不可逆程序与等前向对照](research/IRREVERSIBLE_RESULTS.md)。低阶与局部转移频数逐项匹配。连续和离散读回都达到近满分。相同连续递归在末状态和初态辅助对照中低得多。
- [可逆组合实验](research/COMPOSITION_RESULTS.md)。平行中间监督与显式读回的作用不同，纯符号恢复能力未预测神经模型的泛化。
- 下一验证目标是以第二个开源 checkpoint 和另一算子域复核，同时在固定留出集的同一世界内比较输入覆盖，拆开状态生成失败与使用失败。
- [本轮设计](research/OPEN_MODEL_DESIGN.md) · [文献](research/LITERATURE.md) · [科研日志](research/2026-11-28_LOG.md) · [历史选题依据](research/CANDIDATES.md)
