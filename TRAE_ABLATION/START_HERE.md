# 洛杉矶案件预测第二阶段单项消融

把压缩包解压到训练机**已完成首轮的 scp-police 根目录**，让 TRAE_ABLATION 与 TRAE_HANDOFF、outputs、src 同级。无需复制旧工程覆盖训练机。

1. 用 Trae 打开训练机原项目，选上次训练成功的 Python 环境。
2. 将 [RUN_THIS.txt](RUN_THIS.txt) 全文粘贴给 Trae。默认先开发、验证，再顺序完成 A 和 B 两批训练与统一评价。若只跑首批，用 [RUN_A_ONLY.txt](RUN_A_ONLY.txt) 代替。
3. 中断时粘贴 [RESUME.txt](RESUME.txt)。不要再使用旧迁移包中的初始化指令。
4. 查看 outputs/ablation_v1/STATE.md 和 reports/summary.md。此包仅提供设计、辅助代码和开发指令，训练机的模型加载、训练与评估适配由 Trae 实施。

## 范围和预算

首轮已完成 CTRL、CORE、CORE_TS，种子 2025。本轮复用现有结果，新增 A 组 6 次、B 组 8 次正式训练。按首轮每组约 41 至 49 分钟线性估算，A 约 4 至 5 小时，全套约 10 至 12 小时，不含开发、数据重建和评估。实际耗时取决于硬件和早停。无 M，不换模型，不延长轮数。

## 文件

- [01_design.md](01_design.md) 定义比较与结论边界。[models.csv](models.csv) 给出模型、屏蔽列与维度。[contrasts.csv](contrasts.csv) 明确 16 项比较的方向。
- [02_implementation.md](02_implementation.md) 指导训练机代码改造与恢复。[03_evaluation.md](03_evaluation.md) 规定配对统计与报告。
- plan.py 生成列名与零基索引，并提供 PyTorch 屏蔽函数。paired.py 根据真实逐起点结果做配对检验。test_plan.py 包含合成数据单测。两个基础 CSV 是首轮只读参照，reference.json 保存首轮签名。
- [first_round.md](first_round.md) 为训练机首轮报告快照，供核对使用。
