# study_v1 首批模型训练与冻结测试报告

- 生成时间（本地）：2026-12-22T03:11:38.746717
- 研究设计：500 m 米制网格；12 小时帧；28 帧输入；24 小时目标 Y[t]=C[t]+C[t+1]；回顾性口径；无移动性 M。
- 数据签名：`38c014567ede95b27afef08dc82b7e10b6b92c1318930b690958d49b524572bd`
- 切分签名：`492d30f671a52bc6a777da2776ab05774fb4ad56434250fe89289b573d5b75e2`
- 目标签名：`a5cbb85672887cfceec1cf8232527fac6a0161cb5b16b90e025ac86c3cbdd0ef`
- 切分数量：train=2394，validation=457，test=544（序列起点 s，首预测起点 train=2019-02-12 00:00，test=2023-04-03 12:00，test 末标签终点=2024-01-01 00:00）。
- 概率模型：LightweightDistributionalConvGRU（width=24，四个独立分支）+ Hurdle-Negative-Binomial 头；主指标为面积加权 NLL（有效格 NLL × analysis_weight 求和 ÷ 权重和）。
- 阈值：仅在完整验证集按 F1 最大原则选择（并列取最小阈值），测试阶段固定；PR-AUC 采用同分分组平均精度（与排序无关）。
- 确定性基准：last24=E[Y[t]]=Y[t−2]（过去 24 小时），weekly=Y[t−14]（上周同期）；0/1 分数；无概率分布，NLL 无定义并非零代替。

## 一、实际完成度与运行状态

- 已完成：环境与几何审计、事件清洗与守恒、四源时空特征与两分配、T/S 上下文、缓存与视图、smoke 试跑、CTRL→CORE→CORE_TS 正式训练（seed=2025）、验证后冻结、一次性测试、两项基准、报告与 `first_batch.json`。
- 正式训练没有测试期参与选权重或调阈值；测试指标只在 `freeze.json` 生成后由 `evaluate` 模式一次性计算。
- M（Advan Weekly Patterns）因未发现授权原始文件而跳过：CTRL、CORE、CORE_TS 均不含任何 `M_*` 通道；请求需要 M 的实验会返回明确缺数错误。

## 二、正式模型超参数与训练概况

| 实验      | 最佳 epoch | 停止原因       | 完成轮数 |   验证 NLL |   测试 NLL | 测试 Brier | 测试 PR-AUC |    测试 F1 |   测试 MAE |   阈值 |   参数量 |    训练秒 |
| ------- | -------: | ---------- | ---: | -------: | -------: | -------: | --------: | -------: | -------: | ---: | ----: | -----: |
| CTRL    |       20 | max_epochs |   20 | 0.221038 | 0.224427 | 0.049338 |  0.274813 | 0.320088 | 0.119324 | 0.16 | 36768 | 2482.5 |
| CORE    |       20 | max_epochs |   20 | 0.220890 | 0.224256 | 0.049310 |  0.275748 | 0.321213 | 0.120042 | 0.16 | 38728 | 2913.7 |
| CORE_TS |       20 | max_epochs |   20 | 0.221296 | 0.225035 | 0.049415 |  0.272027 | 0.319952 | 0.122060 | 0.16 | 39348 | 2904.7 |

- 固定超参数：AdamW（lr=1e-4，weight_decay=1e-5）；有效 batch=16（物理批量与梯度累积见各 config）；epoch 上限 20；早停 patience=8、min_delta=1e-4（首轮必存）；ReduceLROnPlateau min，绝对阈值 1e-4，factor=0.5，patience=2，min_lr=1e-6；全局梯度范数裁剪 5.0（累积后一次）；Windows num_workers=0；训练打乱，验证/测试按时间。
- CTRL：allocation=area，通道数=77（fast=16，temporal=14，socioeconomic=26，static=21），物理批量=16，累积=1，设备=cuda，停止原因=max_epochs，最佳轮=20。
- CORE：allocation=mean3，通道数=133（fast=72，temporal=14，socioeconomic=26，static=21），物理批量=16，累积=1，设备=cuda，停止原因=max_epochs，最佳轮=20。
- CORE_TS：allocation=mean3，通道数=147（fast=72，temporal=24，socioeconomic=30，static=21），物理批量=16，累积=1，设备=cuda，停止原因=max_epochs，最佳轮=20。

## 三、测试指标对比（同一目标/掩码/权重/起点）

| 实验      | 类型                                        |   NLL（主） | NLL 说明                                             |    Brier |   PR-AUC | Precision |   Recall |       F1 |   计数 MAE |  计数 RMSE |      ECE |   阈值 |
| ------- | ----------------------------------------- | -------: | -------------------------------------------------- | -------: | -------: | --------: | -------: | -------: | -------: | -------: | -------: | ---: |
| CTRL    | LightweightDistributionalConvGRU+HurdleNB | 0.224427 | hurdle_nb_area_weighted_mean                       | 0.049338 | 0.274813 |  0.258109 | 0.421241 | 0.320088 | 0.119324 | 0.307394 | 0.002931 | 0.16 |
| CORE    | LightweightDistributionalConvGRU+HurdleNB | 0.224256 | hurdle_nb_area_weighted_mean                       | 0.049310 | 0.275748 |  0.258061 | 0.425290 | 0.321213 | 0.120042 | 0.307048 | 0.003118 | 0.16 |
| CORE_TS | LightweightDistributionalConvGRU+HurdleNB | 0.225035 | hurdle_nb_area_weighted_mean                       | 0.049415 | 0.272027 |  0.248766 | 0.448211 | 0.319952 | 0.122060 | 0.307288 | 0.002888 | 0.16 |
| last24  | deterministic_baseline                    |      N/A | deterministic_baseline_no_probability_distribution | 0.093959 | 0.093684 |  0.216108 | 0.216135 | 0.216122 | 0.119108 | 0.419543 | 0.093959 | 0.50 |
| weekly  | deterministic_baseline                    |      N/A | deterministic_baseline_no_probability_distribution | 0.094645 | 0.091810 |  0.210860 | 0.211234 | 0.211047 | 0.119778 | 0.420744 | 0.094645 | 0.50 |

增量（同一测试集，仅作首轮比较，不构成因果识别）：

- CORE − CTRL：面积加权 NLL -0.000170，Brier -0.000028，PR-AUC +0.000935，MAE +0.000718
- CORE_TS − CORE：面积加权 NLL +0.000779，Brier +0.000104，PR-AUC -0.003720，MAE +0.002018

其他次要指标（CRPS、WIS、区间覆盖/宽度、空间容忍度、热点分位数、二项偏差）完整记录在各组 `test_metrics.json` 与 `reports/comparison.csv`；`loss_by_origin.csv` 提供 544 个测试起点的逐起点 NLL 分子与权重和，可复算主指标。

## 四、图表与明细文件

- `reports/figures/calibration_test.svg`
- `reports/figures/validation_nll_curve.svg`
- `reports/figures/incremental_comparison.svg`
- `reports/comparison.csv`：五组测试指标逐列对照（基准 NLL 留空并注明原因）。
- `reports/calibration_{last24,weekly}.csv`、各组 `runs/.../calibration_validation.csv`、`calibration_test.csv`。
- `reports/last24.json`、`reports/weekly.json`、`reports/incremental_deltas.csv`。

## 五、方法与数据口径说明

- 目标为下一 24 小时（两帧）犯罪计数 Y=C[t]+C[t+1]；帧 3651 无完整标签，不填零训练；训练/验证/测试在原始历史与目标间保留 86 帧隔离带。
- 面积加权 NLL 使用 `analysis_weight`（城市内有效格内归一后的面积权重），目标权重不含输入质量掩码；fast 动态特征无效位置按 Q 掩码缩放后置 0。
- 四源事件清洗：键空值保留、批内/跨批重复丢后出现者、签名冲突记录并保留首条；缺失时间不补午夜；24:00 记次日 00:00；C 仅含五项犯罪家族；P/R 按交片权重 W0/WB/WL 分配；mean3=三种分配情景算术平均，U 为跨情景总体标准差。
- 时间上下文：T14/TX10 与 T24 使用本地日历帧与天气小时聚合；major events 日期级活动映射两帧；TX 暖启动按训练输入帧 [56,2477) 中位数填补。
- 社会经济：ACS 2019/2020/2021 快照清理负缺失码后按交叠块组汇总，2022/2023 复用 2021 快照并保留 use_year/source_year 与 acs_data_age；TIGER 几何与城市交片聚合。
- 静态背景：LARIAC 2020 建筑、OSM 道路/POI、商业登记（固定 2020 快照）为回顾性静态背景；POI 分类含 `other` 类别，避免未分类被并入末类。

## 六、限制、缺失与解释边界

- 未纳入移动性 M：缺少授权的 Advan Weekly Patterns 原始文件，没有伪造零访问、静态 POI 替代或模拟人流。
- 回顾性口径：使用已发生事件的最终记录与固定 2020 环境快照；ACS 2022/2023 沿用 2021 属已知时点近似；建筑/路网/POI 为静态回顾背景。
- 观测偏差：犯罪、逮捕、CFS 与 RIPA 拦截均受报告与执法实践影响；预测结果仅描述记录事件的统计模式，不应解释为真实未观测案件、因果识别或实际防控效果。
- 相邻 24 小时标签在时间上重叠，逐起点误差存在相关；不以相邻起点当作独立样本来推断显著性。
- 首轮只检验整体改善与 T/S 联合增量；要分离单一因素（如 S、T、各分配或各通道块）需要后续系统消融。

## 七、证据路径与复现命令

```text
python 1_build_grid_and_env.py
python 2_build_dataset.py
python 3_train_main_model.py   # MODE=smoke -> 写 outputs/study_v1/smoke/smoke_report.json
python 3_train_main_model.py   # MODE=fit   -> 训练 CTRL/CORE/CORE_TS 并写 freeze.json
python 3_train_main_model.py   # MODE=evaluate -> 冻结测试、阈值固定、写 test_metrics 与 loss_by_origin
python 4_train_baselines.py
python 5_evaluate_and_report.py
python TRAE_HANDOFF/verify_training.py
```

- 审计文件：`audit/environment.json`、`audit/geometry.json`、`audit/events_by_year.csv`、`audit/conservation.csv`、`audit/features.json`、`audit/context.json`、`audit/split.json`、`audit/scalers.json`、`audit/views.json`。
- 试跑证据：`smoke/smoke_report.json`（含全城前向与梯度、显存/耗时估计、CORE_TS 两轮断点续跑对照、重载与 NLL 对账）。
- 冻结与清单：`freeze.json`、`first_batch.json`。
- 每组产物：`runs/<experiment>/seed_2025/<run_signature>/` 下的 config、training_log、best_model/last、reload_check、validation/test_metrics、model_report、loss_by_origin、校准表与预测管线证据。

## 八、扩展建议（未在首轮默认启动）

- 若未来取得授权的 Advan Weekly Patterns：先按 `tools/prepare_mobility.py` 与迁移文档核验 261 个周一、发布时点、跨年与覆盖，再以 AM0 对照评估 M 增量；不要回填首轮结果。
- 后续消融：分别移除 T/S、改变 S1/S0、W0/WB/WL/mean3 以及事件块 X/D/RING_RAW/J/U/Q；报告样本量、RD 覆盖分组、稀疏度与时段差异。
- 扩展模型：Poisson AR、XGBoost/LightGBM/CatBoost、LSTM 等须在统一切分、输入与预算下评估；树模型需按内存记录抽样与特征范围。
