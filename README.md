**介绍：** 一个调用 LLM API 进行时空序列预测(交通流量预测)的框架。核心功能亮点如下：

1. 封装了常用操作，如生成数据子集、带缓存的 API 调用、日志和可视化等。
2. 支持快速扩展，可以方便添加多种不同的 API、提示词、数据集。
3. 实现了几种不同的常用提示词和 HA 基准模型。

> 版权所有，如您需要使用本项目(如使用本文档提供的实验结果数据)，请标记出处/引用。

## 项目结构

包依赖以 `pyproject.toml` 为准（核心仅 NumPy、pandas，另有 `excel` / `zotero` / `research` 可选依赖）；`requirements.txt` 是全量开发/实验环境（含 Torch 等），不是安装本库的必需依赖。

项目入口 `main.py`（从仓库根目录运行）：

- `python main.py` 默认按 LargeST 场景导出 `LargeST_view.xlsx`（配置的 `default_format='excel'`）
- `--case {LargeST,PEMS0x,v3}` 切换场景
- `--format {df,latex,excel,json}` 输出形式，不传时按场景配置（`LargeST` / `PEMS0x` 默认 `excel`，`v3` 默认 `df`）
- `--format latex` 输出 LaTeX 表格行，`--output table.tex` 写文本文件
- `--format excel` 导出样式化 Excel（双表头合并单元格、列宽自适应、每列最优加粗 / 次优下划线斜体、数据集分组竖线 + 外圈边框），默认写 `{场景}_view.xlsx`，可用 `--output` 指定路径；单元格正文中的 `\cite{T-xxx}` 引用标记自动摘除并转写为该单元格的 Excel 批注（内容为 `T-xxx`）；`ComparisonConfig.aliases` 可配置模型展示名映射，经 `CitationHandler.alias_formatter` 在渲染期改名，引用与 venue/year 标注保留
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
  - `comparison.py` 提供 `ComparisonConfig`、`Comparison` 和三份 `COMPARISON_CONFIGS`，集中处理筛选、排表及 df/LaTeX/Excel/JSON 导出；参数、快照格式和示例见类与方法注释。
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
- 公开接口：`from llm_tfp import Results, Result, EvaluateResult, Paper, CitationHandler, pdDataFrame2excel, ComparisonConfig, Comparison, COMPARISON_CONFIGS`。核心依赖仅 NumPy、pandas；Excel、Zotero 同步、预测实验分别使用 `excel`、`zotero`、`research` 可选依赖。
- 命名对比可通过 `Comparison(COMPARISON_CONFIGS['LargeST'])` 使用；`export(..., format='json')` 与 `Comparison.from_json(...)` 可保存、恢复结果。实现位于 `llm_tfp.baselines.comparison`，具体约定见接口注释。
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



