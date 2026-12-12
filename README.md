**介绍：** 一个调用 LLM API 进行时空序列预测(交通流量预测)的框架。核心功能亮点如下：

1. 封装了常用操作，如生成数据子集、带缓存的 API 调用、日志和可视化等。
2. 支持快速扩展，可以方便添加多种不同的 API、提示词、数据集。
3. 实现了几种不同的常用提示词和 HA 基准模型。

> 版权所有，如您需要使用本项目(如使用本文档提供的实验结果数据)，请标记出处/引用。

## 可复用的命名对比

- 三个预设集中声明在 `utils/comparison.py`：`LargeST`、`PEMS0x`、`v3`。`main.py` 只解析命令行参数、调用及打印，原参数与默认文件名继续可用。
- `ComparisonConfig` 保存筛选、数据集顺序、排序、显示名与引用、附加 CSV、输出格式和重复项规则；三个预设集中在 `COMPARISON_CONFIGS`，用 `COMPARISON_CONFIGS[key].with_overrides()` 取得独立副本，`with_overrides()` 覆盖顶层字段，`filters` 等映射整体替换。
- `to_dict()` / `from_dict()` 可经 JSON 往返；`from_dict(data, base_dir=...)` 可按配置文件目录解析相对 CSV 路径。配置导入和列举不读取私有 CSV；执行时缺文件会明确报路径。
- `Comparison` 首次取数建立实例快照，`prepare_results()` 生成保留原模型名的干净结果副本，`build_table()`、`to_latex()`、`export()` 共用排表口径。刷新数据时新建实例。传入 `results=已有Results` 后以它作为基础来源。
- 基础来源先按 `filters` 筛选，再合并 `extra_csvs`；附加数据不套用基础来源的论文/标签筛选。`v3.csv` 仍为私有文件，不随 wheel 发布；独立安装时可覆盖 `extra_csvs` 指向本地文件。
- 三个旧预设显式使用 `duplicate_policy='mean'`，保留原视图对同模型同数据集多条记录求均值的规则；新配置默认 `error`，别名碰撞也提示核对。数据集视图一次展示一个预测步，overall 使用 `horizons=[-1]`。
- 三个旧预设保持降序 `ascending=False`；可覆盖为 True。MAPE 沿用结果库的百分数单位，转换 BasicTS 比例时仍由调用方乘 100。
- 库方法返回数据、文本或导出路径，不打印。Excel 按需加载 `excel` 可选依赖，DataFrame/LaTeX 可独立使用。

```python
from llm_tfp import Comparison, COMPARISON_CONFIGS

config = COMPARISON_CONFIGS['LargeST'].with_overrides()
comparison = Comparison(config.with_overrides(name_style='plain', ascending=True))
df = comparison.build_table()
text = comparison.to_latex()
comparison.export('comparison.xlsx', format='excel')
saved_config = config.to_dict()
```

## JSON 对比快照

- `comparison.export('comparison.json', format='json')` 导出完整快照；命令行支持 `python main.py --case LargeST --format json --output comparison.json`。省略 `--output` 时打印纯 JSON。
- `Comparison.from_json(path)` 或 `Comparison.from_dict(data)` 恢复快照，之后可调用 `prepare_results()`、`build_table()`、`to_latex()` 或再次导出。恢复时使用快照中的结果、展示名和论文信息，不重新加载基线、私有 CSV 或当前论文目录，也不重新筛选。
- 快照字段
  - `schema='llm_tfp.comparison'`、`schema_version=1`：格式与版本。
  - `config`：本次对比配置，保留来源路径用于追溯。
  - `results`：未聚合、未改名的原始记录，字段沿用结果 CSV，包括模型、数据集、指标、划分、窗口、预测步、标签和 `source`。
  - `units`：MAE/RMSE 使用原目标量单位，MAPE 固定按结果库的百分数约定保存；例如 12 表示 12%，重新读为 Results 时不再乘 100。
  - `display_names`、`papers`：原模型名到展示名、论文引用及 CCF 等元数据的快照。
  - `view.columns`、`view.rows`：排好序的矩阵，列为 `[数据集, 指标]`，每行包含展示模型名及对应数值数组。board 或其他页面可直接读取矩阵，也可使用原始记录重新排表。
- 原始 `source` 原样保留，若来源中已有 run/seed/审计信息，不会被压成展示标签；快照不生成原数据中没有的任务身份。
- 缺失指标与表格缺项使用 `null`；不写非标准 `NaN`，拒绝无穷值。读取时校验版本、单位、原始记录及矩阵一致性。`mean` 布局只影响矩阵，原始重复记录仍全部保存。

```python
from llm_tfp import Comparison, COMPARISON_CONFIGS

comparison = Comparison(COMPARISON_CONFIGS['LargeST'])
comparison.export('comparison.json', format='json')
saved = Comparison.from_json('comparison.json')
results = saved.prepare_results()
df = saved.build_table()
```

## 项目结构

包依赖以 `pyproject.toml` 为准（核心仅 NumPy、pandas，另有 `excel` / `zotero` / `research` 可选依赖）；`requirements.txt` 是全量开发/实验环境（含 Torch 等），不是安装本库的必需依赖。

项目入口 `main.py`（从仓库根目录运行）：

- `python main.py` 默认按 LargeST 场景导出 `LargeST_view.xlsx`（场景 dict 里配了 `format='excel'`）
- `--case {LargeST,PEMS0x,v3}` 切换场景
- `--format {df,latex,excel,json}` 输出形式，不传时按场景配置（`LargeST` / `PEMS0x` 默认 `excel`，`v3` 默认 `df`）
- `--format latex` 输出 LaTeX 表格行，`--output table.tex` 写文本文件
- `--format excel` 导出样式化 Excel（双表头合并单元格、列宽自适应、每列最优加粗 / 次优下划线斜体、数据集分组竖线 + 外圈边框），默认写 `{场景}_view.xlsx`，可用 `--output` 指定路径；单元格正文中的 `\cite{T-xxx}` 引用标记自动摘除并转写为该单元格的 Excel 批注（内容为 `T-xxx`）；场景 dict 可配 `alias={'裸模型名': '新名字'}`，经 `CitationHandler.alias_formatter` 在渲染期改名，引用与 venue/year 标注保留
- `df` 格式下 `--output` 写纯文本文件
- `excel` 输出中，CCF-A 论文对应模型的第一列模型名加粗，其余（含无元数据）保持常规字体；`latex` / `df` 输出不对模型名做任何斜体或加粗装饰
- `--name-style {plain,cite,paper}` 模型名渲染：`plain` 原样 / `cite` 注入引用键 / `paper` 显示为 `Model (VENUE YEAR)` 再注入引用键，venue/year 有其一即标注、全缺时降级（默认按场景配置）
- `--ccf-a` 只保留发表于 CCF-A 的论文对应的模型
- `--year START END` 只保留论文发表年份在区间内的模型，如 `--year 2025 2026`
- `--ccf-a` / `--year` 均基于 `papers.json` 元数据快照筛选，可与任意场景、输出格式组合

数据集 `data/`

- > `raw/` 原始数据 (自行下载，如参考 [STD-MAE](https://github.com/Jimmy-7664/STD-MAE) 的 `raw_data/`，目前无使用)
  >
- `processed/` 参考 [BasicTS](https://github.com/GestaltCogTeam/BasicTS) datasets (`all_data.zip `)，形成如 `processed/PEMS03` 的目录结构。

数据处理等 `utils/`

- `datasets/` 数据集操作

  - `graphHandler.py` 图读取和基本操作
  - `timeHandler.py` 计算数据集的时间
  - `statHandler.py` 基于数据集计算数据集统计量(如历史平均)
  - `calcHandler.py` 基于数据计算数据集统计量(如均值、自相关)
  - `dataset.py` 数据集读取和划分
  - `handler.py` 上面内容的捆绑包
  - `data.py` 输入、输出、真实值、评估结果集成及其存取
  - `converter.py` 实现多数据源的格式转换与变换
- `metrics/` 评价指标实现参考 [BasicTS](https://github.com/GestaltCogTeam/BasicTS)

  - `evaluation.py` 进行准确率评估
  - `plot.py` 绘图可视化对比结果
- `common/` 基础通用代码

  - `log.py` 输出、日志、格式转换
  - `tex.py` 处理 LaTeX 格式转换的辅助函数
  - `excel.py` DataFrame 导出样式化 Excel（合并表头、列宽自适应、最优/次优标注、`\cite{}` 转单元格批注；`row_labels` 支持多列行标识，`hidden_labels` 可隐藏指定标识列）
- `baselines/` 基准模型：历史平均基线实现、各论文公开结果的汇总对比，以及 LaTeX 引用与论文元数据管理

  - `abandoned/HA.py`，历史平均值，不同节点、不同时间片、星期的三维度的平均值用作预测
  - `results.py` 对基准模型结果进行多角度展示对比等；`Paper` dataclass 聚合模型名 / 引用键 / venue / 年份 / CCF 等级，`flit` 支持按论文元数据筛选
  - `citations.py` 维护 LaTeX 引用，给结果注入引用；`paper()` 一次查表构建 `Paper`，`render` 配合 `Paper.display` 按显示名渲染，`alias_formatter()` 在渲染前按裸模型名替换显示名
  - `citations.json` 可自行更换的模型->引用映射表
  - `papers.json` 论文元数据快照（引用键 -> venue/year/CCF，空值字段省略），由 `CitationHandler.sync_from_zotero()` 从本地 Zotero API 分页拉取生成；运行时只读快照，Zotero 不可用或返回空结果时不会覆盖
  - `ccfA.json` / `ccfB.json` CCF 第七版（项目口径）A / B 类目录数据（缩写 -> 全称）
  - `ccfCatalog.py` CCF-A/B 目录常量与 venue 三步匹配（反例 / 词命中 / 相似度），等级判定 A/B 两表合成（缩写冲突 A 优先）；可 `python -m utils.baselines.ccfCatalog` 统计 Zotero 命中情况
  - `baselineResults.csv` 部分经典基准模型结果
  - `rawResultParser.py` 辅助中间函数，解析论文原始表格结果数据
  - `rawResults.py` 一些论文文本原始结果
  - `eda/` 对多个数据集的一些统计脚本和观察结论(详见文件夹内 `.md`说明，如 [此处](https://lr580.github.io/llm4traffic_prediction/) 在线可视化查看 LargeST 数据集图结构)

提示词工程实验：`prompt/`

- `query.py` 带缓存的封装 API 查询
- `prompt.py` 不同的提示词方案
- `model.py` 主体类，执行实验

单元测试、调试代码等：`unittest/`

- `prompt_test.py` 执行提示词工程小批量数据集实验



## 提示词工程

[提示词工程](docs/提示词工程.md)，点击查看。包含：

- 几种提示词 (普通 / +历史平均 / +邻居信息等)设计的例子

## 实验结果

[实验结果](docs/实验结果.md)，包含：

- 基准模型 (历史平均) 的全测试集结果 PEMS0x, LargeST
- PEMS0x 对随机样本的提示词结果对比



其它文档：

- [可行性分析](docs/可行性分析.md)，包括对 API 调用的时空开销估算；本地部署 Qwen 小模型的准确率

## 作为独立 Python 库使用

- 要求 Python 3.10+。在使用方环境中安装：`python -m pip install -e ../llm_tfp`；Excel 功能使用 `python -m pip install -e "../llm_tfp[excel]"`。也可构建 wheel 后独立安装，无须保留相邻目录。
- 公开接口：`from llm_tfp import Results, Result, EvaluateResult, Paper, CitationHandler, pdDataFrame2excel`。核心依赖仅 NumPy、pandas；Excel、Zotero 同步、预测实验分别使用 `excel`、`zotero`、`research` 可选依赖。
- 原始源码 `utils/` 通过标准打包配置映射为 `llm_tfp`，避免安装全局 `utils`、`prompt` 或 `main` 模块；原来的 `python main.py` 和 `from utils.baselines import Results` 仍可在本仓库使用，同一套源码维护两种入口。
- wheel 包含公开基准 CSV、引用键、论文元数据和 CCF 快照。`v3.csv`、`gwnet_rag.csv` 为本地实验结果，不随库分发；原脚本的 v3 场景仍从本仓库读取。
- `Result.evaluateResult.mape` 不自动换算。论文 CSV / 展示使用百分数；BasicTS 的 MAPE 比例须在构造结果时乘 100。`EvaluateResult.from_predictions()` 兼容原预测评估，返回比例并按需加载实验依赖。

```python
from llm_tfp import Results, pdDataFrame2excel

results = Results.get_baseline_results().flit(datasets=['SD'], tags='2019')
print(results.to_latex_table(datasets=['SD']))
pdDataFrame2excel(results.dataset_view(['SD']), 'comparison.xlsx')
```

- 安装后可在任意工作目录运行 `python -m unittest discover -s <本项目绝对路径>/tests -v` 检查公共接口、打包数据与可选依赖隔离。



