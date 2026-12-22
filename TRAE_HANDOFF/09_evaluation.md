# 09 · 一次性测试、报告与最终验收

先检查冻结清单、三个配置、目标和权重签名。仅对冻结的三组完整模型和两项基准进行正式测试。每个预测起点都使用同一目标、有效掩码和权重。检查时间有序与无重复。若评估中断，优先复用已确认完整的预测产物；禁止按测试指标更换特征、阈值或权重。需要修正评价 bug 时记录版本和原因。

## 两项基准

在 4_train_baselines.py 修正原 weekly_seasonal 使用 28 个半日帧的错误。令 t 为 24h 目标起始帧，Y[t]=C[t]+C[t+1]。last24 用 Y[t−2]，weekly 用 Y[t−14]。二者在预测时都已结束。用过去量作期望值，是否大于零作确定性 0/1 分数，按相同分析域评估。确定性基准的分布 NLL 无可比定义时填空并标明原因，禁止伪造概率分布或以零代替。单测设计成上一周与上两周值不同，防止退回错误窗口。

## 报告的主次指标

- 主指标 area_weighted_nll，即所有有效格负对数似然乘分析权重后求和，再除同一权重和。重算并与 loss_by_origin.csv 对账。目标权重不含输入质量掩码。概率与计数的 Hurdle 参数、期望、截断口径、稳定性处理和训练损失一致。
- 报告 Brier、AP、Precision、Recall、F1、计数 MAE/RMSE、校准曲线与 ECE，保留原有 CRPS、WIS 及空间容忍度、热点分位数作为次要研究指标。PR 曲线以同分数分组的平均精度 AP 计算，字段 pr_auc 并在报告注明定义。尤其不能让两个确定性基准因同分样本顺序取得不同 AP。无定义指标明确说明，不能替代主指标。阈值从完整验证集选择，测试固定。
- 每组记录切分数量、参数量、有效批量、种子、设备、训练时长、早停依据、缺失处理与运行版本。比较 CTRL 与 CORE 的整体变化，CORE 与 CORE_TS 的 T/S 联合增量。分开报告 RD 无覆盖/单区/多区、稀疏度和时段差异与样本量。可报告逐起点配对差异，不能把有重叠的相邻 24h 标签当作独立样本。
- 展示校准图、验证 NLL 曲线和增量对比图，保留明细 CSV 与可读的中文 Markdown 总结。记录几何修复、ACS 重用、2020 环境快照、回顾性发生时间、未纳入 M、执法与报告观测偏差。不得把记录预测结果表述为因果识别、实际防控效果或未观测案件真值。

## 文件合同

以下路径从 `outputs/study_v1/` 起算。JSON 使用 UTF-8、有限数字、完整精度和相对路径。正式产物必须由实际计算生成。

| 文件 | 必备内容 |
|---|---|
| 每组 config.json、training_log.csv、best_model.pt、last.pt、reload_check.json | 见 08 |
| 每组 validation_metrics.json、test_metrics.json | n_sequences、area_weighted_nll、brier、pr_auc、f1、count_mae、decision_threshold，另含扩展指标。分别为 457 与 544 条序列 |
| 每组 model_report.json | status 为 complete，best_epoch 为从 1 起的整数，stop_reason 为 early_stopping 或 max_epochs，split_counts 为 train、validation、test 三项实际计数 |
| 每组 loss_by_origin.csv | 544 行测试序列。target_interval_start、nll_sum、weight_sum 分别为唯一时间、加权 NLL 分子及有效权重和。时间为当地无时区 ISO 格式，按半日升序 |
| reports/last24.json 和 reports/weekly.json | split_signature、test_sequences、brier，以及各基准其他指标 |
| reports/comparison.csv | experiment 列含 CTRL、CORE、CORE_TS、last24、weekly，逐列测试指标，注明空值原因 |
| reports/summary.md | 中文结果、超参数、实际完成度、限制、证据路径、复现命令及扩展建议 |
| freeze.json | 见 08 |
| first_batch.json | 全部组测试与报告完成后原子写入，status=complete、mode=formal、data_signature、split_signature、target_signature、split_counts 和 runs。runs 为三组 ID 映射到相对输出根的目录字符串，不含输出根本身 |

验收按以下顺序执行。

1. 独立进程加载每个 best_model.pt 与配置，复核预测和冻结签名。审计报告含环境、几何、事件守恒、时间分解、T/S、缩放及试跑证据。输出根的 audit/ 放 environment.json、geometry.json、events_by_year.csv、conservation.csv、features.json、context.json、split.json、scalers.json、views.json。试跑记录放 smoke/smoke_report.json。
2. 从工程根运行 `python TRAE_HANDOFF/verify_training.py`。它检查文件与统计的一致性，无法代替真实重载和数据科学审计。测试前运行会返回 NOT VERIFIED，符合预期。保持脚本原样，以实际输出修复不一致。
3. 更新 STATE.md，并在目标机会话中报告真实已执行命令、三组最佳 epoch、验证和测试指标、基准差异、可恢复目录、剩余研究局限。缺少证据的项目写明未完成。
