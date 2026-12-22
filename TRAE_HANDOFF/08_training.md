# 08 · 正式训练、续跑和冻结

默认队列为 CTRL → CORE → CORE_TS，种子均为 2025。按实际可用设备依次跑完，避免三个进程争抢同一显存。先完成三组 train/validation，再一起冻结测试。其余 21 个规格不默认启动。

## 预先固定的参数

| 参数 | 设置 |
|---|---|
| 研究版本 | study_v1，回顾口径、无 M、500 m、28 帧输入、2 帧目标 |
| 模型 | LightweightDistributionalConvGRU，width=24，Hurdle-NB |
| 优化器 | AdamW，lr=1e-4，weight_decay=1e-5 |
| 有效 batch | 16。按试跑确定物理批量与梯度累积 |
| epoch | 上限 20，验证 area_weighted_nll 越小越好 |
| 早停 | 首个有效轮次必存，改善要求 best−current > 1e−4，连续 8 轮不满足则停 |
| 调度器 | ReduceLROnPlateau，min，绝对阈值 1e-4，factor=0.5，patience=2，min_lr=1e-6 |
| 梯度 | 全局范数上限 5.0，完成累积后裁剪一次 |
| 加载 | Windows 先 num_workers=0，训练打乱，验证测试按时间，drop_last=False |

物理批量可选 16/8/4/2/1。OOM 先释放失败批次、降低物理批量，按目标有效批量累积，必要时检查内存映射、验证输出暂存和激活检查点。每次更新按该组实际有效权重总和归一，末尾不足也更新。不同微批权重不同时不简单平均。显存调整重新验证并记录。不得以随意缩短历史、砍掉通道或改网格解决 OOM。耗时较长时开启本地可恢复训练进程、保留无缓冲日志和 PID，检查实际持续进展。不随意终止其他任务或修改系统电源设置。

## 落盘与状态

输出根记作 OUT = outputs/study_v1。正式目录建议用 `runs/<experiment>/seed_2025/<run_signature>/`。每个实验记录以下文件，精确字段见 [验收脚本](verify_training.py)。

- config.json 写入 mode=formal、experiment、seed、allocation、channels、data_signature、split_signature、target_signature、view_signature、run_signature、设备、全部超参数、数据口径、版本和时间范围。channels 为对象，键为 fast、temporal、socioeconomic、static，值为按 channels.csv 原始顺序筛选的列名数组。签名至少 12 字符，建议用完整 SHA-256。
- training_log.csv 每轮一行，从 1 开始，列至少 epoch、train_nll、validation_nll、learning_rate、elapsed_seconds。validation_nll 为本轮全样本面积加权 NLL。写入 last.pt、best_model.pt、运行日志和当前状态。若恢复时末尾日志与检查点不一致，核对检查点后修复重复或漏记，保留原件。
- 加载最佳权重，在全部 457 个验证序列上计算概率，按验证集 F1 最大原则确定阈值，记录扫描范围、候选点与并列选择规则。保存 validation_metrics.json 和校准表。独立重建模型并在固定验证批上以 FP32 复核最佳权重，写 reload_check.json 的 passed、max_abs_diff 和批次标识。
- model_report.json 记录每组状态、最佳 epoch、停止原因、运行时间和实际统计。训练完成且未测试时记 fitted，测试完成后才标 complete。完整训练遇到任何异常保留 failed 或 interrupted 及错误信息。

## 冻结

全部组验证完成后，在 OUT 写 freeze.json。它包含 split_signature、各实验的 run_signature、配置摘要、验证阈值、最佳权重 SHA-256、冻结时间和评价口径。runs 是按 CTRL、CORE、CORE_TS 索引的对象，每项至少包含 best_sha256 和 threshold。测试不再参与选权重或调整阈值。三组共用数据签名、切分签名和目标签名，各自的视图与运行签名独立。

开始前先确认前一次进程状态与锁。只在相同签名、完备证据和相同模式下跳过或断点恢复。意外退出按最后完整 epoch 恢复。若某组失败，保存现场并完成其余可独立项，修复后续跑。不得把异常结束标作早停。冻结生成后接着执行 09。
