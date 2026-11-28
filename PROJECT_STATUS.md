# 项目状态

更新于 2026-11-28。用户已指定深挖方向一。研究主线为**高阶训练覆盖如何与可读回的中间状态共同影响组合泛化**。

- 本轮完成 [匹配监督、符号恢复、状态读回和稀疏预算验证](research/COMPOSITION_RESULTS.md)。计算和标签数匹配时，支持差在随机双射和可逆仿射中复现。并行中间标签扩大覆盖差，状态读回在随机双射中消除覆盖差。
- 简单符号恢复能力与局部转移最大覆盖这两类预测未通过神经实验。负结果、理论范围和复现配置均记录于 [设计](research/COMPOSITION_DESIGN.md) 和 [结果](research/COMPOSITION_RESULTS.md)。
- 下一轮优先级是不可逆的 typed DSL 与推理预算对照。确认领域外迁移后再训练开放权重语言模型。
- 历史材料为 [选题依据](research/CANDIDATES.md)、[资源审计](research/RESOURCE_AUDIT.md)、[初轮先导](research/EXPERIMENTS.md) 和 [文献记录](research/LITERATURE.md)。
