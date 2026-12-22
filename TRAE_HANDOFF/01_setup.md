# 01 · 在训练机上确认迁移和算力

请直接在目标机实施。当前包是可迁移工程。原电脑绝对盘符、Python 解释器和已安装的包均不应写死。

1. 确认根目录下有 0 至 5 六个入口、src、data、docs、tools、tests 和 TRAE_HANDOFF。先检查工作区修改，保留原始文件，不覆盖另一份未提交的工程。用可用的 Python 3.10+ 先跑 `python TRAE_HANDOFF/preflight.py`。预检只需标准库，打印 MISSING 代表还需安装，TRANSFER OK 只证明文件校验成功。它读取 [inputs.csv](inputs.csv) 比对 27 份数据共 5,839,714,573 字节、4 张分类表及实验合同。找不到文件先检查是否解压为两层 scp-police。若已有其它版本，另存并标明差异，正式复现使用当前快照。
2. 这批输入已包括 ACS JSON、TIGER 压缩包、城市边界、警区、道路建筑、事件记录、日历和天气，不需要 Census 密钥。不要直接运行 0，原版会检查旁文件并尝试联网重下。若确实缺数先恢复第二包。包中不含密钥、可能含查询串的 provenance、旧的 processed、模型权重或 Advan 访问量。研究数据只在当前授权环境本地处理。
3. 检查已有环境并优先复用可运行的环境。若需新建，建议 Python 3.11 64 位隔离环境。以下 Windows PowerShell 示例假定 py 可用。其他平台在新环境使用对应 Python 路径。不要覆盖系统已有 CUDA 或全局包。

```powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r TRAE_HANDOFF/requirements-core.txt
```

4. 单独检查 NVIDIA 驱动、GPU 型号和剩余显存。通过 [PyTorch 安装选择器](https://pytorch.org/get-started/locally/)选择匹配当前系统与驱动的 torch 构建，用同一个解释器安装。已经能正常运行时保留原构建。树模型用 [可选依赖](requirements-trees.txt)，缺失不影响首轮。环境建议范围未在目标机锁定，实际安装后保存解析出的版本和计算后端。对齐解释器与 Trae 终端，Windows 上不要误用商店占位 python.exe。

```powershell
& $py -m pip check
& $py TRAE_HANDOFF/preflight.py
& $py -c "import torch, scipy, pandas, pyarrow, shapely, pyproj, geopandas, pyogrio, fiona, tabulate, requests, tqdm, matplotlib; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(pyogrio.list_drivers().get('OpenFileGDB')); print(pyproj.CRS.from_epsg(32611))"
& $py docs/spatiotemporal_plan/formula_check.py
```

5. 实测一个 GPU 矩阵乘法及反向传播，读一次 GeoJSON、GDB 图层和 Parquet。记录 torch 构建、GPU 和内存、可用盘、CPU 核数、环境依赖。CPU 可以跑几何、数据准备、测试和小批次试跑。若没有可用 GPU，先估算 CPU 单轮耗时，按本机可行性继续正式任务，明确所用设备；不能把 CPU 试跑算作正式训练。
6. 按 152×95×3652 的 float32 画布估计，单个动态通道约 0.196 GiB，72 个约 14.14 GiB，101 个约 19.84 GiB。还要计算解压、三情景表、缓存副本和临时文件。先估算峰值，优先使用有效格紧凑存储和分块读写。避免把多份稠密张量并存或在磁盘不足时覆盖已有结果。

**验收**　输出 `outputs/study_v1/audit/environment.json` 与依赖快照，更新 STATE。旧 audit_existing.py 只针对原机 v9 表，迁移包不带这些表，无需重建错误版本来运行它。移动性测试需要网格，放在 02 后执行。
