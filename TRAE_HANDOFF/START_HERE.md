# 在另一台电脑上用 Trae 完成训练

交付日期为 2026-12-21。工程名 scp-police。包内 Python 主程序是当前研究起点，重构与正式训练由目标机器上的 Trae 执行。先让 Trae 读总指令，直接运行原版 3 会使用旧实验定义。

## 迁移只需要三步

1. 复制 SCP_01_Trae_Project.zip 和 SCP_02_Input_Data.zip 到目标电脑。第一包含指令、项目源码、研究文档、工具和四张分类表。第二包是 27 份输入，解压约 5.44 GiB。将两包解压到同一个空父目录，允许合并同名目录。两个压缩包都自带一层 scp-police。已有项目有新改动时，请另建目录比对，避免覆盖。
2. 在 Trae 打开同时包含 `0_obtain_data.py`、`src/`、`data/` 和 `TRAE_HANDOFF/` 的 scp-police 根目录。数据应在 `data/crime/2nrs-mtv8.csv`，不要多嵌一层。建议使用本地 SSD，并为中间结果留出数十 GiB 额外空间。数据包有事件级记录，只在研究环境本地使用，不要上传给外部服务。
3. 打开 [粘贴给 Trae 的首条指令](RUN_THIS.txt)，全文复制到能够编辑项目和执行终端命令的 Trae 会话。允许它在当前项目中实现、测试、训练并记录结果。中断或换会话时复制 [续接指令](RESUME.txt)。

## 首轮训练范围

| 实验 | 动态 | 时间 T | 年度 S | 静态 | 合计 | 目的 |
|---|---:|---:|---:|---:|---:|---|
| CTRL | 16 | 14 | 26 | 21 | 77 | 同一背景下的四源当前量参照 |
| CORE | 72 | 14 | 26 | 21 | 133 | 时间分解、邻域及三情景差异 |
| CORE_TS | 72 | 24 | 30 | 21 | 147 | 同时加入 T、S 扩展 |

三组都保留 T、S、地理、建筑、道路及 POI。首轮按种子 2025 顺序训练，另含过去 24 小时与上周同期两项参照。所有实验用同一套修正后的目标和时间切分。模型仍为 LightweightDistributionalConvGRU 加 Hurdle-NB。先重建、后试跑、再正式训练和冻结测试。首轮可检验整体改善，单独分离各因素需继续做消融。

尚无 Advan 授权数据，不影响首轮。获取数据后按 [移动性阶段](05_mobility.md) 启动 162/176 通道版本。旧稿的 118 项不包含 S 和完整静态背景。162/176 为含 M 的候选通道数，均不代表已完成训练。

## 去哪里看结果

- 实时交接记录由 [STATE.md](STATE.md) 管理。长训练可查看每组 training_log.csv 和最近一次 last.pt。
- 正式输出固定放在 `outputs/study_v1/`。完成时有 `first_batch.json`、`freeze.json`、`reports/comparison.csv`、`reports/summary.md` 与三套可重新加载的权重。
- `python TRAE_HANDOFF/preflight.py` 校验迁移文件，不做训练。`python TRAE_HANDOFF/verify_training.py` 只在正式训练及测试完成后运行，检查结果是否一致。
- 想查具体实现口径请读 [总指令](00_master.md)、[176 列候选特征](channels.csv)、[24 个实验规格](experiments.csv)、[全流程验收要求](09_evaluation.md)。后续研究任务在 [扩展实验](10_extensions.md)。

训练机尚未实测，运行时长、可用显存、合适的物理批量和最终指标均由目标机器实测。两个压缩包均未包含虚拟环境、旧处理缓存、私人密钥或 Advan 实际访问量。
