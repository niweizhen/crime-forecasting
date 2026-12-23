# 02 训练机改造与验收

## 1. 识别已有工程

在训练机原项目读取实际代码，找到特征生产、通道筛选、共享缓存、模型初始化、训练/恢复、验证阈值与测试入口。先检查脚本有无导入副作用。记录实际文件和行号。保留用户现有改动及首轮所有产物。以下命令从项目根目录执行。

```powershell
python TRAE_HANDOFF/verify_training.py
python TRAE_ABLATION/plan.py --root .
python TRAE_ABLATION/test_plan.py
```

第一项为首轮文件一致性检查，第二项检查三种签名、样本数、三组实际配置与原通道表，第三项为工具单测。训练机 PyTorch 测试必须真实通过。若实际结构不同，仅在第二阶段编写适配器读取等价证据，保留原验收脚本与签名检查。原项目若有文件缺失，先查真实路径和现有备份，继续独立开发与合成试验，不能对未确认身份的首轮结果直接做比较。

## 2. 实现独立入口

新增 tools/run_ablation.py 和必要的 src 适配模块，复用首轮数值实现与训练过程，不重写原实验表，不向旧 preflight 注册新组。按实际项目调整导入路径，使根目录以下命令可用。工作根为 outputs/ablation_v1/，阶段性数据仅写入 data/processed/ablation_v1/。首轮目录只读，禁止把旧缓存复制成 14 份。

```powershell
python tools/run_ablation.py audit --phase all
python tools/run_ablation.py smoke --phase all
python tools/run_ablation.py fit --phase all --seed 2025 --resume
python tools/run_ablation.py freeze --phase all --seed 2025
python tools/run_ablation.py evaluate --phase all --seed 2025
python tools/run_ablation.py report --phase all --seed 2025
python tools/run_ablation.py verify --phase all --seed 2025
```

支持 --phase A 或 all，all 顺序先 A 后 B。阶段不作为单组签名的一部分。若已有 A 结果，后续 all 复用相同签名的冻结 A 结果，只训练或评估尚未完成的配置，另存扩展冻结清单。禁止按 A 测试结果调整 B。

## 3. 将消融接入真实数据与模型

- 从 TRAE_ABLATION.plan 导入 make、check、mask_batch。调用 specs=check(make())。phase=reuse 仅作对照。按 specs[name]['channels'] 逐分支严格校验顺序。索引为 fast 分支零基位置，不可用全表编号。模型传入实际分支宽度，不能用 active 或 total 作为卷积宽度。
- 从对应 base 获取视图，allocation 字段优先于 base。AREA_NO_U 需要 CORE 宽度的 area 数据，不能直接拿 CTRL 的 16 列，也不能用 mean3 屏蔽 U 就当作 area。检查实际 W0 对 P/R 原始量、全部滚动项和邻环的影响。若缓存不全，按同一首轮网格和源区计数补建缺失视图，重用相同规则按训练期拟合。U 不在 area 中定义，四个已知禁用槽置零，逐列留痕。其他缺列不得静默补零。
- 三情景对照抽查 P/R 先分配、再求趋势及残差，最后用 ddof=0 求 U。检查 W0、WB、WL 是否分别守恒，建筑与道路回退率和各 U 的非零率。抽查均匀历史 6、本期 10、份额 0.5/0.7/0.4 时残差为 2/2.8/1.6，均值约 2.13333，U 约 0.49889。核查过去 56 帧、当前 28 帧输入及 2 帧目标的端点。
- 在所有缩放和缺失处理之后、可学习层之前用 fast = mask_batch(fast, axis, specs[name])。轴由真实张量布局确定，例如 B,T,C,H,W 为 2。训练、验证、测试、重载共用一处处理。禁止原地写入共享缓存。所有新增实验从头初始化，不从 CORE 微调。TPLUS、SPLUS 用首轮已有 TX 和 SX 选择对应分支，不采用零槽替代。
- 掩码前后对同批输入逐列断言。禁用列全零，其他列与对应分配视图逐值一致，其他三个分支、目标和权重不变。对禁用列注入有限扰动，eval 预测应不变。检测错轴、漏列、缓存串用和重复运行。用生产加载和实际模型做每组小批前反向、恢复与重载测试。试跑与正式权重分开。用首轮已有验证样本核对适配前后 CORE 输出，不为调试调用旧测试集。

## 4. 保持训练条件

沿用首轮目标、掩码、时区、序列 ID 和 2394/457/544 共同切分。ConvGRU width=24、Hurdle-NB、AdamW、学习率 1e-4、weight_decay 1e-5、有效批量 16、上限 20 轮、早停 8、min_delta 1e-4、梯度裁剪 5，调度与损失归一规则见 TRAE_HANDOFF/08_training.md 并核对首轮真实代码。每组独立重置种子和采样器，尽量复用训练顺序。先物理批量 16，显存不足时记录实际微批和按有效权重累积情况。不得为节省时间删样本、改分辨率或缩短历史。

每组 runs/<ID>/seed_2025/<签名>/ 保存 config、训练日志、best_model.pt、last.pt、验证结果、重载检查、测试结果与逐起点损失。签名包括原始数据/切分/目标、视图与缩放版本、列序、allocation、屏蔽列与位置、代码、模型、超参和种子。保存 RNG、优化器、调度器、混合精度、最佳值与早停状态。原子写入，进程锁防重复。顺序训练，记录 PID 和日志到 STATE.md。签名相同且完整的任务跳过，断点从最后完整轮续跑。监控到选定阶段全部完成。
