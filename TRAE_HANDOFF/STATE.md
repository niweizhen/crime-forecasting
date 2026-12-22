# Trae 任务交接记录

初始状态为迁移包已在原机制作，目标机尚未执行。请就地更新。可用状态为 pending、running、passed、failed、blocked、skipped_missing_M。不同状态用实际文件和日志支持。

| 阶段 | 状态 | 证据路径、结果、时间 |
|---|---|---|
| 01 环境和传输 | passed | `outputs/study_v1/audit/environment.json`；`outputs/study_v1/logs/01_geometry.log`；Python 3.10，torch 2.11.0+cu128，RTX 5090 D v2 24 GB，32 GB RAM，磁盘余约 1.5 TB；2026-12-21 |
| 02 几何与事件 | passed | `data/processed/study_v1/grid_meta.json`、`grid_reference.parquet`、`rings.parquet`、`rd_weights.parquet`、`static_grid.parquet`、`analysis_grid.geojson`；`outputs/study_v1/audit/geometry.json`、`events_by_year.csv`、`conservation.csv`；C/A/P/R 守恒 `valid_events == allocated_count` 均通过；POI 未分类修复为 `other` 类别；中心与真实点行列回填 100%；权重和误差≤1e-6 |
| 03 时间空间融合 | passed | 四源特征 `data/processed/study_v1/features/{area,mean3}/fast_features.npy` (72×3652×6121 float32)；`outputs/study_v1/audit/features.json` 公式对照、56 帧前史、未来扰动不变、环无自环/重复、环均值暴力对照、分配守恒全部 passed；area 与 mean3 差异及 U 统计已记录 |
| 04 T、S 和静态特征 | passed | `outputs/study_v1/audit/context.json`；T14/TX10/T24 时间上下文，S26/SX4（ACS 2019/2020/2021 清理负码、块组交叠 S1/S0、2022/2023 复用 2021 并保留 data_age），static 21 列；天气 12 小时聚合、重大活动日期映射两帧、训练输入帧 [56,2477) 中位数填补 |
| 05 M | skipped_missing_M | 未发现授权 Advan Weekly Patterns 原始文件；`tools/prepare_mobility.py` 运行未生成输出；`tests/test_prepare_mobility.py` 6 项通过；`study_core.require_mobility_ready` 对 M 实验返回明确缺数错误，三组实验均不含 `M_*` |
| 06 共同切分与缓存 | passed | `outputs/study_v1/audit/split.json`、`scalers.json`、`views.json`；`data/processed/study_v1/native/split_index.parquet`；split_counts train=2394/validation=457/test=544，首预测起点 train=2019-02-12 00:00、test=2023-04-03 12:00，末标签终点 2024-01-01 00:00；视图分支计数 CTRL 16/14/26/21、CORE 72/14/26/21、CORE_TS 72/24/30/21；只读训练实际输入帧拟合缩放；缓存布局 fast=(T,152,95,72) canvas float32、temporal=(24,T)、socio=(30,5,6121)、static=(21,6121) |
| 07 试跑与断点 | passed | `outputs/study_v1/smoke/smoke_report.json`；全城前向≥2 次参数更新、分支梯度有限非零、显存峰值 CTRL 8.33 GiB/CORE 15.10 GiB/CORE_TS 15.13 GiB；CORE_TS 2 轮中断续跑与未中断参考一致（`continuity_checks.passed=true`）；重载 FP32 差 0.0、NLL 对账差 <1e-7；`smoke/smoke_report_fp32_phys8.json` 保留早期 FP32 试跑；bf16 试跑因续跑 1e-4 级漂移未采用，最终保持 FP32、物理批量 16、持久 pinned fast 缓冲 |
| 08 CTRL 2025 | passed | `outputs/study_v1/runs/CTRL/seed_2025/0ba898f3270e.../`；20 轮（max_epochs），最佳 epoch 20，验证 NLL 0.2210376169，阈值 0.16；reload passed，NLL 对账 2.47e-08 |
| 08 CORE 2025 | passed | `outputs/study_v1/runs/CORE/seed_2025/a5789d682cc6.../`；20 轮（max_epochs），最佳 epoch 20，验证 NLL 0.2208903225，阈值 0.16；reload passed，NLL 对账 8.77e-10 |
| 08 CORE_TS 2025 | passed | `outputs/study_v1/runs/CORE_TS/seed_2025/05d40845e22b.../`；20 轮（max_epochs），最佳 epoch 20，验证 NLL 0.2212961458，阈值 0.16；reload passed |
| 08 冻结 | passed | `outputs/study_v1/freeze.json`；三组 run_signature、best_sha256、threshold 与各自配置/权重/验证一致；冻结后仅 evaluate 模式读取测试 |
| 09 两基准与三组正式测试 | passed | `outputs/study_v1/reports/last24.json`、`weekly.json`；测试 544 序列，阈值固定为验证 0.16；CTRL test NLL 0.2244267044 / Brier 0.049338 / PR-AUC 0.274813 / F1 0.320088；CORE 0.2242562615 / 0.049310 / 0.275748 / 0.321213；CORE_TS 0.2250348306 / 0.049415 / 0.272027 / 0.319952；last24 Brier 0.093959 / PR-AUC 0.093684 / F1 0.216122；weekly Brier 0.094645 / PR-AUC 0.091810 / F1 0.211047；基准 NLL 因无概率分布留空并注明原因；逐起点 `loss_by_origin.csv` 复算误差<1e-5 |
| 09 报告及验收 | passed | `outputs/study_v1/reports/comparison.csv`、`summary.md`、`figures/*.svg`、`incremental_deltas.csv`、`outputs/study_v1/first_batch.json`；`python TRAE_HANDOFF/verify_training.py` 退出码 0，输出 `CTRL/CORE/CORE_TS OK 20 epochs ... FIRST BATCH FILE CHECK PASSED`；`tests/test_study_v1.py` 14 项通过，`tests/test_prepare_mobility.py` 6 项通过 |

## 最近交接摘要（2026-12-22 03:15 +08:00）

- 工作目录：`c:\Users\1\Desktop\nwc\crime forecasting demo1`
- 解释器：`C:/Users/1/miniconda3/envs/ajy_scp/python.exe`（Python 3.10；torch 2.11.0+cu128；CUDA 12.8；RTX 5090 D v2 24 GB；RAM 31.8 GB；磁盘可用约 1498 GB）
- 改过的文件：`src/study_core.py`（点位回填、时间解析含前导零/24:00 修正、事件去重、序列切分、缩放、ACS 语义、环邻接）、`src/common_utils.py`（Hurdle-NB 逐格损失/全局分子分母、阈值搜索、分组 AP、评估指标、自动 JSON）、`1_build_grid_and_env.py`（几何/交片/权重/静态、POI `other` 类别修复、环境缓存）、`2_build_dataset.py`（事件/时间/社会/特征/缓存与视图）、`3_train_main_model.py`（四分支模型、smoke/fit/evaluate 分离、断点续跑、重排加载与持久 pinned 缓冲）、`4_train_baselines.py`、`5_evaluate_and_report.py`（纯 SVG 图表，因本机 numpy.linalg 触发 Windows 0xc06d007f 崩溃，未使用 matplotlib）、`tools/prepare_mobility.py`（study_v1 网格路径）、`tests/test_study_v1.py`（新建）、`tests/test_prepare_mobility.py`（已适配）。
- 数据签名：`38c014567ede95b27afef08dc82b7e10b6b92c1318930b690958d49b524572bd`
- 切分签名：`492d30f671a52bc6a777da2776ab05774fb4ad56434250fe89289b573d5b75e2`
- 目标签名：`a5cbb85672887cfceec1cf8232527fac6a0161cb5b16b90e025ac86c3cbdd0ef`
- 视图签名：CTRL `f3f3d736c394a5e040b2f59af1689538b04d63d038b68fadc429720e45977353`；CORE `9b02afe89577c3e8fd62b7e3e86e8fee9116a0086461d6f302a382d5a0f4f025`；CORE_TS `1a94400f18aed394949965897144a690f2d345f97bf40667c1746e2ddd9e181f`
- 实验配置签名：CTRL `0ba898f3270e2a24476c524e43e8915124393fea5e8cb9dcae034791c09b55d7`；CORE `a5789d682cc61465fd298236fe6dc0a4633fbf2bed170e4638cb14e58197eae8`；CORE_TS `05d40845e22b55cd6d48869c713fe257e1c9b594ee4734e903a2300102617ed4`
- 最近完成的命令与退出码：`1_build_grid_and_env.py`（0）、`2_build_dataset.py`（0）、`3_train_main_model.py` smoke（0）、`3_train_main_model.py` fit（0，01:25:03–03:04:04 完成 CORE/CORE_TS 并写 freeze）、`3_train_main_model.py` evaluate（0，写入三组 test_metrics/calibration_test/loss_by_origin 并置 model_report=complete）、`4_train_baselines.py`（0）、`5_evaluate_and_report.py`（0）、`python TRAE_HANDOFF/verify_training.py`（0）、`tests/test_study_v1.py`（14/14 通过）、`tests/test_prepare_mobility.py`（6/6 通过）。
- 后台进程：无活动训练进程。历史日志：`outputs/study_v1/logs/01_geometry.log`、`02_dataset.log`、`03_smoke.log`、`03_fit.log`、`03_evaluate.log`。最近日志增长：`03_fit.log` 于 03:04:04 写入 freeze 完成；`03_evaluate.log` 于 03:08:45 完成。
- 最新 epoch/最佳 epoch：三组均 20/20，best_epoch=20（验证 NLL 最低在末轮，early stopping 未触发）；CTRL 总训练约 20×2.05 min，CORE/CORE_TS 每轮约 2.4 min。
- 当前阻塞项：无（验收通过）。
- 已知局限：M 缺失；ACS 2022/2023 复用 2021 快照；LARIAC/OSM/商业登记为固定 2020 回顾性静态背景；回顾性事件记录存在报告与执法偏差；相邻 24 h 标签重叠；CORE_TS 的验证/测试 NLL 略差于 CORE，联合增量在本首轮未显示稳定正增益，需按预注册消融与更多随机种子复核，不应据此因果解释。
- 下一条可直接执行的命令：`C:/Users/1/miniconda3/envs/ajy_scp/python.exe TRAE_HANDOFF/verify_training.py`（期望退出码 0）。

## 追加日志

### 2026-12-21 至 2026-12-22（Asia/Shanghai）
- 环境、几何与事件：修复点位回填用投影坐标、POI 面要素代表点、POI `other` 类别被误并入末类的问题；修复 24:00 重复进位与 `0045` 前导零时间解析；完成 C/A/P/R 清洗守恒与几何审计，见 `outputs/study_v1/audit/geometry.json`、`events_by_year.csv`、`conservation.csv`。
- 特征、T/S 与缓存：完成 area/mean3 两分配、三情景 P/R、U 与掩码；完成 T14/TX10/T24、S26/SX4、static21；切分与缩放仅拟合训练输入帧 [56,2477)，缓存采用 fast canvas 布局；见 `data/processed/study_v1/` 与 `outputs/study_v1/audit/{features,context,split,scalers,views}.json`。
- 训练与验收：smoke 通过后正式训练 CTRL/CORE/CORE_TS（seed=2025，FP32，有效 batch=16，物理 batch=16，AdamW lr=1e-4 wd=1e-5，上限 20 轮）；冻结后一次性测试；两项确定性基准；图表、摘要、`first_batch.json` 与 `verify_training.py` 均通过。见 `outputs/study_v1/reports/summary.md`、`outputs/study_v1/freeze.json`、`outputs/study_v1/first_batch.json`、`outputs/study_v1/smoke/smoke_report.json`。
