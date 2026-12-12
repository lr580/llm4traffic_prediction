"""配置、执行并导出模型结果对比。

ComparisonConfig 描述选数与排表规则，Comparison 在首次取数后缓存本次结果。
COMPARISON_CONFIGS 中提供 LargeST、PEMS0x 和本地 v3 三份配置；导入模块不读 CSV、不写文件。
已安装库可从 llm_tfp 或 llm_tfp.baselines 导入公开对象，源码入口位于本模块。
常见调用：
    comparison = Comparison(COMPARISON_CONFIGS['LargeST'])
    results = comparison.prepare_results()
    table = comparison.build_table()
    comparison.export('comparison.json', format='json')
    restored = Comparison.from_json('comparison.json')

原始模型名与展示名分别保留。指标遵循结果库约定：MAE/RMSE 使用目标量单位，MAPE 使用百分数。
"""
from __future__ import annotations

import json
import math

from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import NoReturn

import pandas as pd

from .citations import CitationHandler
from .results import Paper, Result, Results
from ..evaluation import EvaluateResult
from ..common import bold_column_min_in_latex_table, pdDataFrame2excel, pdDataFrame2str


JSON_SCHEMA = 'llm_tfp.comparison'
JSON_SCHEMA_VERSION = 1
JSON_UNITS = {'mae': 'target', 'mape': 'percent', 'rmse': 'target'}


def _reject_json_constant(value) -> NoReturn:
    """拒绝 JSON 标准之外的 NaN、Infinity 常量。"""
    raise ValueError('JSON 不支持非标准数值常量：' + value)


@dataclass(frozen=True)
class ComparisonConfig:
    """一次结果对比的配置，不包含实验结果本身。

    filters 只筛选基础来源，extra_csvs 在筛选之后追加；datasets 则控制最终表格的范围和顺序。
    从注册表取配置后，建议调用 with_overrides() 获取独立副本，再调整本次条件。构造和覆盖会深拷贝内部容器；冻结字段绑定并不禁止直接修改字典内容。
    to_dict()/from_dict() 用于保存和恢复配置；包含结果、展示名和矩阵的完整快照由 Comparison 的同名方法处理。
    配置校验不检查附加文件是否存在；实际读取延迟到 prepare_results()。
    """

    key: str
    """ 稳定名称，用于预设查找和默认导出文件名，不含路径分隔符。 """
    title: str = ''
    """ 展示标题；空字符串表示沿用 key。 """
    description: str = ''
    """ 比较范围及解释限制，可为空。 """
    filters: dict = field(default_factory=lambda: {'split': '6:2:2', 'horizons': [-1]})
    """基础来源的筛选条件，支持 datasets、models、split、tags、inLen、outLen、horizons，以及 ccf、venues、year_range、include_unknown。
    未指定 split 时使用 6:2:2，未知划分应显式设为 ''；horizons=[] 或 [-1] 表示 overall，每次最多选择一个预测步。
    这些条件在合并 extra_csvs 前执行；论文筛选使用 external_cites 补充的元数据。
    """
    datasets: tuple[str, ...] = ()
    """ 展示的数据集及顺序；空元组表示展示筛选后全部数据集。 """
    sort_by: tuple[str, str] | None = None
    """ 排序列，例如 ('SD', 'MAE')；None 表示沿用视图顺序。 """
    ascending: bool = False
    """ 是否升序排列；默认 False。 """
    extra_csvs: tuple[Path, ...] = ()
    """筛选基础结果后追加的 CSV，通常用于个人主模型；不再套用基础来源的 filters。
    相对路径以执行时的工作目录为准，或在 from_dict(base_dir=...) 时指定基准目录；文件到 prepare_results() 才检查和读取。
    """
    name_style: str = 'plain'
    """ 模型名格式：plain、cite 或 paper，分别表示原名、引用、论文信息及引用。 """
    aliases: dict[str, str] = field(default_factory=dict)
    """ 在展示时，模型名可以重映射为其他展示名。映射字典为 {模型名: 展示名} """
    external_cites: dict[str, str] = field(default_factory=dict)
    """模型名到额外论文引用键的映射，例如 {'ARIMA': 'O-64'}。
    用于论文元数据筛选、展示引用和 Excel 模型名的 CCF 字体标注；不修改公开引用文件。
    """
    default_format: str = 'df'
    """默认导出格式：df、latex、excel 或 json；export(format=...) 和命令行 --format 可临时覆盖。
    df 为表格文本，json 保存配置及原始结果以便恢复；默认文件名由 key 和格式扩展名组成。
    """
    latex_bold_best: bool = True
    """ 是否在 LaTeX 中加粗每列最小值，不改变 Excel 的原有样式规则。 """
    duplicate_policy: str = 'error'
    """同展示模型名、同数据集出现多条结果时的处理方式：error 报错，mean 对所选记录求均值。
    别名碰撞同样视为重复；mean 不代表按 seed 配对，也不按测试指标择优。三份旧预设显式使用 mean 保留原出表口径。
    """

    def __post_init__(self) -> None:
        """校验筛选、排表和输出字段，并复制内部容器。

        未指定 split 时采用 6:2:2，未指定 horizons 时采用 overall；未知划分应显式填写空字符串。
        数据集视图一次只接受一个预测步，展示数据集不能重复，排序指标限 MAE/MAPE/RMSE。
        字段未知、类型错误或取值冲突时抛出 ValueError；本方法不读取配置所引用的 CSV。
        """
        if not isinstance(self.key, str) or not self.key.strip() or any(char in self.key for char in '/\\') or self.key in ('.', '..'):
            raise ValueError('key 必须是非空名称，不能包含路径分隔符')
        if not isinstance(self.title, str) or not isinstance(self.description, str):
            raise ValueError('title 和 description 必须是字符串')
        if not isinstance(self.filters, dict):
            raise ValueError('filters 必须是字典')
        allowed = {'datasets', 'split', 'tags', 'inLen', 'outLen', 'models', 'horizons', 'ccf', 'year_range', 'venues', 'include_unknown'}
        unknown = set(self.filters) - allowed
        if unknown:
            raise ValueError('未知筛选字段：' + ', '.join(sorted(unknown)))
        filters = deepcopy(self.filters)
        filters.setdefault('split', '6:2:2')
        filters.setdefault('horizons', [-1])
        for name in ('datasets', 'models', 'ccf', 'venues'):
            if name in ('datasets', 'models') and name in filters and filters[name] is None:
                raise ValueError(name + ' 必须是字符串序列')
            if filters.get(name) is not None:
                if not isinstance(filters[name], (list, tuple)) or not all(isinstance(value, str) for value in filters[name]):
                    raise ValueError(name + ' 必须是字符串序列')
                filters[name] = list(filters[name])
        horizons = filters['horizons']
        if not isinstance(horizons, (list, tuple)) or len(horizons) > 1 or any(type(value) is not int or value == 0 or value < -1 for value in horizons):
            raise ValueError('数据集对比一次只接受一个预测步；overall 使用 [-1]')
        filters['horizons'] = list(horizons)
        for name in ('split', 'tags'):
            if name in filters and not isinstance(filters[name], str):
                raise ValueError(name + ' 必须是字符串；未知划分可明确填写空字符串')
        for name in ('inLen', 'outLen'):
            if name in filters and type(filters[name]) is not int:
                raise ValueError(name + ' 必须是整数')
        years = filters.get('year_range')
        if years is not None:
            if not isinstance(years, (list, tuple)) or len(years) != 2 or any(type(value) is not int for value in years) or years[0] > years[1]:
                raise ValueError('year_range 必须是起止年份，且起始年份不晚于结束年份')
            filters['year_range'] = tuple(years)
        for name in ('ascending', 'latex_bold_best'):
            if type(getattr(self, name)) is not bool:
                raise ValueError(name + ' 必须是布尔值')
        if 'include_unknown' in filters and type(filters['include_unknown']) is not bool:
            raise ValueError('include_unknown 必须是布尔值')
        if isinstance(self.datasets, str) or not isinstance(self.datasets, (list, tuple)) or not all(isinstance(value, str) and value for value in self.datasets) or len(set(self.datasets)) != len(self.datasets):
            raise ValueError('datasets 必须是不重复的非空数据集名称序列')
        datasets = tuple(self.datasets)
        sort_by = self.sort_by
        if sort_by is not None:
            if not isinstance(sort_by, (list, tuple)) or len(sort_by) != 2 or not all(isinstance(value, str) for value in sort_by) or sort_by[1] not in ('MAE', 'MAPE', 'RMSE') or (datasets and sort_by[0] not in datasets):
                raise ValueError('sort_by 必须是展示范围内的数据集和 MAE/MAPE/RMSE')
            sort_by = tuple(sort_by)
        if not isinstance(self.extra_csvs, (list, tuple)) or not all(isinstance(value, (str, Path)) and str(value) for value in self.extra_csvs):
            raise ValueError('extra_csvs 必须是文件路径序列')
        for name in ('aliases', 'external_cites'):
            value = getattr(self, name)
            if not isinstance(value, dict) or not all(isinstance(key, str) and isinstance(item, str) for key, item in value.items()):
                raise ValueError(name + ' 必须是字符串映射')
            object.__setattr__(self, name, deepcopy(value))
        if self.name_style not in ('plain', 'cite', 'paper') or self.default_format not in ('df', 'latex', 'excel', 'json') or self.duplicate_policy not in ('error', 'mean'):
            raise ValueError('name_style、default_format 或 duplicate_policy 不受支持')
        object.__setattr__(self, 'filters', filters)
        object.__setattr__(self, 'datasets', datasets)
        object.__setattr__(self, 'sort_by', sort_by)
        object.__setattr__(self, 'extra_csvs', tuple(Path(value) for value in self.extra_csvs))

    def to_dict(self) -> dict:
        """返回可经 JSON 保存的配置字典，不包含结果。

        datasets、sort_by、年份区间转换为列表，extra_csvs 中的 Path 转换为字符串。
        返回值与当前配置的内部容器隔离，修改返回字典不会影响本对象；路径仍保留原来的相对或绝对形式。
        如需连同原始记录和表格一起保存，使用 Comparison.to_dict() 或 export(format='json')。
        """
        data = asdict(self)
        data['datasets'] = list(self.datasets)
        data['sort_by'] = list(self.sort_by) if self.sort_by is not None else None
        data['extra_csvs'] = [str(path) for path in self.extra_csvs]
        if data['filters'].get('year_range') is not None:
            data['filters']['year_range'] = list(data['filters']['year_range'])
        return data

    @classmethod
    def from_dict(cls, data: dict, *, base_dir: str | Path | None = None) -> ComparisonConfig:
        """从配置字典恢复对象，并按需解析相对文件路径。

        data 必须包含 key，其余字段与构造参数相同；未知字段和非法取值抛出 ValueError。
        base_dir 为配置文件所在目录时，相对 extra_csvs 路径以该目录为准；None 保留相对路径，执行时由当前工作目录解释。
        此方法只恢复配置，不读取 CSV，也不恢复结果缓存。返回对象与传入字典隔离。
        """
        if not isinstance(data, dict):
            raise ValueError('对比配置必须是字典')
        unknown = set(data) - {item.name for item in fields(cls)}
        if unknown:
            raise ValueError('未知配置字段：' + ', '.join(sorted(unknown)))
        if 'key' not in data:
            raise ValueError('对比配置缺少 key')
        config = cls(**deepcopy(data))
        if base_dir is not None:
            object.__setattr__(config, 'extra_csvs', tuple(path if path.is_absolute() else Path(base_dir) / path for path in config.extra_csvs))
        return config

    def with_overrides(self, **changes) -> ComparisonConfig:
        """返回覆盖指定顶层字段后的独立配置，并重新校验。

        changes 使用构造字段名，例如 name_style='plain' 或 ascending=True。
        filters、aliases 等映射整体替换，不做嵌套合并；只调整一个筛选项时可传 filters={**config.filters, 'models': ['STGCN']}。
        返回对象及其内部容器均与原配置隔离，原配置或全局注册项不会被这次覆盖修改。
        """
        data = self.to_dict()
        data.update(deepcopy(changes))
        return type(self).from_dict(data)


class Comparison:
    """按配置准备结果、生成表格并导出，供命令行和外部程序共用。

    基础来源为传入的 Results；省略时使用库内公开基准。首次 prepare_results() 先按 filters 筛基础来源，再追加 extra_csvs，随后缓存本次结果。
    prepare_results() 保留原模型名和来源，build_table() 才在副本上应用展示名、数据集范围、重复项策略及排序。库方法不打印，输出提示由命令行负责。
    源文件或调用方数据变化后，如需重新取数，应新建 Comparison；当前实例和各次返回副本相互隔离。
    MAPE 按百分数使用，例如 12 表示 12%；从 BasicTS 的比例指标构造 Results 时由调用方先乘 100，本类不会再换算。
    JSON 快照包含原始结果、配置、展示信息和矩阵，from_json()/from_dict() 恢复时不依赖原文件。
    """

    def __init__(self, config: ComparisonConfig, results: Results | None = None) -> None:
        """建立一次对比，复制配置和可选的基础结果。

        config 为 ComparisonConfig；results 为已有 Results，None 才表示使用库内公开基准。
        传入 results 时不会暗中叠加公开基准，但配置中的 extra_csvs 仍会在筛选之后追加。
        构造时复制调用方数据，不读取 CSV；传入类型不匹配时抛出 TypeError。
        """
        if not isinstance(config, ComparisonConfig):
            raise TypeError('config 必须是 ComparisonConfig')
        if results is not None and not isinstance(results, Results):
            raise TypeError('results 必须是 Results 或 None')
        self.config = config.with_overrides()
        self._input = deepcopy(results)
        self._resolved = None
        self._paper_meta = {}
        self._display_names = None

    def prepare_results(self) -> Results:
        """准备并返回保留原模型名的原始结果副本。

        处理顺序为：取得基础来源及论文信息，按 filters 筛选，再合并 extra_csvs。CCF、年份、标签等筛选只作用于基础来源，附加 CSV 不会被再次筛选。
        附加来源通过 Results.merge 合并，仅移除整条内容完全一致的重复记录；同模型不同实验仍保留，是否求均值留到 build_table() 决定。
        首次成功后缓存结果和基础来源的论文信息；后续调用不重读文件，每次返回深拷贝。字段 source、标签、划分与原始指标保留，模型名不加别名或引用。
        缺少附加 CSV 时抛出 FileNotFoundError；CSV 解析错误由读取接口报告。MAPE 沿用百分数，不自动转换。
        """
        if self._resolved is None:
            base = deepcopy(self._input) if self._input is not None else Results.get_baseline_results()
            paper_meta = {result.model: CitationHandler.paper(result.model, self.config.external_cites) for result in base}
            resolved = base.flit(**deepcopy(self.config.filters), paper_meta=paper_meta, inner=False)
            additions = []
            for path in self.config.extra_csvs:
                if not path.is_file():
                    raise FileNotFoundError(f'对比集 {self.config.key} 缺少附加 CSV：{path}；可通过 with_overrides(extra_csvs=[...]) 指定本地文件')
                additions.append(Results.from_csv(path, keep_default_na=False))
            if additions:
                resolved = Results.merge(resolved, *additions)
            self._paper_meta = paper_meta
            self._resolved = resolved
        return deepcopy(self._resolved)

    def _display(self) -> tuple[Results, list[Paper]]:
        """生成展示副本及与每条结果一一对应的论文信息。

        普通实例按 name_style 和 aliases 渲染模型名，供表格及 Excel 的 CCF 字体标注使用；原始缓存不变。
        从 JSON 恢复的实例使用保存的展示名和论文信息，不查询当前引用目录，避免重新打开后标签变化。
        """
        results = self.prepare_results()
        papers = [self._paper_meta.get(result.model, Paper(result.model)) for result in results]
        if self._display_names is not None:
            for result in results:
                result.model = self._display_names[result.model]
            return results, papers
        formatter = {'plain': lambda paper: paper.model, 'cite': Paper.display_cite, 'paper': Paper.display}[self.config.name_style]
        if self.config.aliases:
            formatter = CitationHandler.alias_formatter(self.config.aliases, formatter)
        if self.config.aliases or self.config.name_style != 'plain':
            CitationHandler.render(results, formatter=formatter, externalCite=self.config.external_cites)
        return results, papers

    def build_table(self) -> pd.DataFrame:
        """返回模型为行、数据集和指标为多级列的 pandas 表格。

        先应用模型展示名，再按 datasets 限定范围并保留其顺序；指标列为 MAE、MAPE、RMSE，排序使用 sort_by 和 ascending。
        duplicate_policy='error' 时，同展示模型名、同数据集出现多条记录会抛出 ValueError，别名碰撞也在这里发现。'mean' 按这些记录求均值，不自动挑测试成绩最好的一次，也不执行配对种子统计。
        缺少的组合由 pandas 表示为缺失值；空选择返回空表。结果非空但指定排序列无结果时抛出 ValueError。
        此方法返回新表，不改原始记录；数据准备及缓存规则见 prepare_results()。
        """
        results, _ = self._display()
        visible = Results(results=[result for result in results if not self.config.datasets or result.dataset in self.config.datasets])
        records = visible.to_dataframe()
        if self.config.duplicate_policy == 'error' and records.duplicated(['model', 'dataset']).any():
            duplicates = records.loc[records.duplicated(['model', 'dataset'], keep=False), ['model', 'dataset']].drop_duplicates()
            raise ValueError('同模型、同数据集存在多条结果，请明确筛选或选择 duplicate_policy="mean"：' + str(duplicates.to_dict('records')))
        frame = visible.multi_index_view('dataset', list(self.config.datasets) if self.config.datasets else None)
        if not frame.empty and self.config.sort_by is not None:
            if self.config.sort_by not in frame.columns:
                raise ValueError('排序列没有结果：' + str(self.config.sort_by))
            frame = frame.sort_values(by=self.config.sort_by, ascending=self.config.ascending)
        return frame

    def to_latex(self) -> str:
        """按 build_table() 的范围和排序返回 LaTeX 表格行文本。

        latex_bold_best 为 True 时加粗各列最小值，缺失值显示为横线；返回正文行，不创建文件或打印。
        需要写文件时使用 export(path, format='latex')，排表冲突与异常沿用 build_table()。
        """
        text = pdDataFrame2str(self.build_table(), prefix='')
        if self.config.latex_bold_best:
            text = bold_column_min_in_latex_table(text)
        return text.replace('nan', '-')

    def _view_dict(self) -> dict:
        """把展示表转换为 JSON 可用的列定义与数值矩阵。

        columns 的每项为 [数据集, 指标]；rows 的每项含展示模型名 model 和与列顺序对应的 values。
        缺失单元格转换为 None，序列化后为 null；原始重复记录由完整快照中的 results 另行保存。
        """
        frame = self.build_table()
        values = frame.astype(object).where(frame.notna(), None).values.tolist()
        return {'columns': [list(column) for column in frame.columns], 'rows': [{'model': str(model), 'values': row} for model, row in zip(frame.index, values)]}

    def to_dict(self) -> dict:
        """返回包含数据的完整对比快照，供程序复用或持久化。

        返回字典包含：
            schema、schema_version：稳定的格式标识和版本，独立于 Python 模块存放路径。
            config：配置字典，路径保留用于追溯。
            results：未聚合、未改名的原始记录，字段沿用 Results.ORDERS；source 原样保留，不生成不存在的 run 或审计身份。
            units：MAE/RMSE 使用目标量单位，MAPE 为 percent；12 表示 12%，恢复时不再乘 100。
            display_names、papers：原模型名对应的展示名、引用及论文信息。
            view：按配置生成的展示矩阵，columns 为 [数据集, 指标]，rows 包含 model 和 values。

        原始缺失指标和矩阵缺项转换为 None；mean 布局只合并矩阵，results 仍保留各条原始记录。
        返回容器不共享实例数据，本方法不写文件；严格 JSON 数值检查由 to_json() 执行。
        """
        results = self.prepare_results()
        displayed, _ = self._display()
        records = results.to_dataframe()
        records = records.astype(object).where(records.notna(), None).to_dict('records')
        display_names = {raw.model: rendered.model for raw, rendered in zip(results, displayed)}
        papers = {result.model: asdict(self._paper_meta.get(result.model, Paper(result.model))) for result in results}
        return {'schema': JSON_SCHEMA, 'schema_version': JSON_SCHEMA_VERSION, 'units': dict(JSON_UNITS), 'config': self.config.to_dict(), 'results': records, 'display_names': display_names, 'papers': papers, 'view': self._view_dict()}

    def to_json(self, *, indent: int | None = 2) -> str:
        """把完整对比快照序列化为标准 JSON 文本，不写文件。

        indent 默认为 2，None 表示不缩进；中文直接保留。字段定义及 MAPE 百分数约定见 to_dict()。
        指标和矩阵中的缺失值写为 null；遇到无穷值等非标准 JSON 数值时抛出 ValueError，不输出 NaN/Infinity 常量。
        文件导出使用 export(path, format='json')；若已取得文本，可先 json.loads()，再交给 Comparison.from_dict() 恢复。
        """
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent, allow_nan=False)

    @classmethod
    def from_dict(cls, data: dict) -> Comparison:
        """校验并恢复完整对比快照，返回可以再次排表或导出的 Comparison。

        data 来自 Comparison.to_dict() 或 JSON 解析结果；仅接受当前 schema、版本及指标单位。
        校验原始记录字段、有限指标、模型与展示信息对应关系，以及 view 与重新排表的内部一致性；不匹配时抛出 ValueError。缺失指标恢复为 NaN，历史数值型标签保留原值。
        恢复过程不重跑 filters，不加载公开基准或 extra_csvs，也不查询当前论文目录；即使原 CSV 已不存在，仍能读取本次保存的结果。
        返回的是保存时的数据快照；配置中的路径用于追溯。结构校验不替代原实验的运行审计。
        """
        if not isinstance(data, dict) or data.get('schema') != JSON_SCHEMA or type(data.get('schema_version')) is not int or data['schema_version'] != JSON_SCHEMA_VERSION:
            raise ValueError('不支持的对比快照格式或版本')
        if data.get('units') != JSON_UNITS:
            raise ValueError('对比快照指标单位不匹配，MAPE 必须为 percent')
        config = ComparisonConfig.from_dict(data.get('config'))
        if not isinstance(data.get('results'), list):
            raise ValueError('对比快照 results 必须是记录列表')
        results = []
        for record in data['results']:
            if not isinstance(record, dict) or set(record) != set(Results.ORDERS):
                raise ValueError('对比快照结果字段不完整或含未知字段')
            for name in ('model', 'dataset', 'source'):
                if not isinstance(record[name], str) or (name in ('model', 'dataset') and not record[name]):
                    raise ValueError('对比快照结果字段必须是字符串：' + name)
            tag = record['tags']
            if not isinstance(tag, str) and (type(tag) not in (int, float) or not math.isfinite(tag)):
                raise ValueError('对比快照 tags 必须是字符串或有限数值标签')
            if record['split'] is not None and not isinstance(record['split'], str):
                raise ValueError('对比快照 split 必须是字符串或 null')
            if any(type(record[name]) is not int for name in ('inLen', 'outLen', 'horizon')) or record['horizon'] == 0 or record['horizon'] < -1:
                raise ValueError('对比快照窗口与预测步必须是有效整数')
            metrics = {}
            for name in ('mae', 'mape', 'rmse'):
                value = record[name]
                if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
                    raise ValueError('对比快照指标必须是有限数值或 null：' + name)
                metrics[name] = float('nan') if value is None else float(value)
            results.append(Result(model=record['model'], dataset=record['dataset'], evaluateResult=EvaluateResult(**metrics), split=record['split'], inLen=record['inLen'], outLen=record['outLen'], horizon=record['horizon'], source=record['source'], tags=record['tags']))
        names = {result.model for result in results}
        display_names = data.get('display_names')
        paper_data = data.get('papers')
        if not isinstance(display_names, dict) or set(display_names) != names or not all(isinstance(value, str) for value in display_names.values()) or not isinstance(paper_data, dict) or set(paper_data) != names:
            raise ValueError('对比快照展示名或论文元数据与原始模型不对应')
        papers = {}
        for model, paper in paper_data.items():
            if not isinstance(paper, dict) or set(paper) != {item.name for item in fields(Paper)} or paper.get('model') != model:
                raise ValueError('对比快照论文元数据字段不完整或模型不匹配')
            if any(not isinstance(paper[name], str) for name in ('model', 'cite', 'venue', 'ccf')) or (paper['year'] is not None and type(paper['year']) is not int):
                raise ValueError('对比快照论文元数据类型不匹配')
            papers[model] = Paper(**paper)
        comparison = cls(config, results=Results(results=results))
        comparison._resolved = deepcopy(comparison._input)
        comparison._paper_meta = papers
        comparison._display_names = deepcopy(display_names)
        if data.get('view') != comparison._view_dict():
            raise ValueError('对比快照矩阵与原始记录或配置不一致')
        return comparison

    @classmethod
    def from_json(cls, path: str | Path) -> Comparison:
        """读取 JSON 文件并恢复完整对比快照。

        path 为文件路径，相对路径以当前工作目录为准；接受 UTF-8 和带 BOM 的 UTF-8。
        文件需由 export(format='json') 或同格式程序生成，不是只有配置的字典。格式、单位和矩阵校验见 from_dict()；NaN/Infinity 常量会直接被拒绝。
        返回实例可调用 prepare_results()、build_table()、to_latex() 和 export()，不会依赖原基线或私有 CSV。
        文件访问异常沿用 OSError，JSON 语法错误及快照校验错误为 ValueError。
        """
        data = json.loads(Path(path).read_text(encoding='utf-8-sig'), parse_constant=_reject_json_constant)
        return cls.from_dict(data)


    def export(self, path: str | Path | None = None, *, format: str | None = None) -> Path:
        """将当前对比写入文件并返回实际 Path，适合脚本和外部程序调用。

        path 省略时按 key 生成当前目录下的 {key}_view 文件；format 省略时采用 config.default_format。
        支持 df、latex、excel、json，对应默认扩展名 .txt、.tex、.xlsx、.json。Excel 会把显式路径扩展名改为 .xlsx；其他格式保留显式路径。
        df 写表格文本，latex 写表格行，excel 沿用最优值/引用批注及 CCF 字体样式，json 写可独立恢复的完整快照。
        父目录应已存在，同名文件会被覆盖；本方法不打印。写入内容使用本实例缓存，刷新源数据需新建实例。
        只有 Excel 分支加载 openpyxl，缺依赖时抛出 ImportError；文件访问异常和排表、JSON 数值异常分别沿用相应接口。
        """
        fmt = format or self.config.default_format
        if fmt not in ('df', 'latex', 'excel', 'json'):
            raise ValueError('format 必须是 df、latex、excel 或 json')
        destination = Path(path) if path is not None else Path(f'{self.config.key}_view' + {'df': '.txt', 'latex': '.tex', 'excel': '.xlsx', 'json': '.json'}[fmt])
        if fmt == 'excel':
            results, papers = self._display()
            bold_index = {result.model for result, paper in zip(results, papers) if paper.ccf == 'A'}
            destination = destination.with_suffix('.xlsx')
            try:
                pdDataFrame2excel(self.build_table(), destination, bold_index=bold_index)
            except ModuleNotFoundError as exc:
                if exc.name == 'openpyxl' or (exc.name or '').startswith('openpyxl.'):
                    raise ImportError('Excel 导出需要可选依赖，请安装 llm-tfp[excel]') from exc
                raise
        else:
            text = self.to_json() if fmt == 'json' else self.to_latex() if fmt == 'latex' else str(self.build_table())
            destination.write_text(text, encoding='utf-8')
        return destination


BASELINES_DIR = Path(__file__).resolve().parent
COMPARISON_CONFIGS = {
    'LargeST': ComparisonConfig(
        key='LargeST',
        title='LargeST 公开基线',
        filters=dict(split='6:2:2', tags='2019', horizons=[-1], inLen=12, outLen=12),
        datasets=('SD', 'GBA', 'GLA', 'CA'),
        sort_by=('SD', 'MAE'),
        name_style='paper',
        default_format='excel',
        duplicate_policy='mean',
    ),
    'PEMS0x': ComparisonConfig(
        key='PEMS0x',
        title='PEMS0x 公开基线',
        filters=dict(split='6:2:2', datasets=['PEMS03', 'PEMS04', 'PEMS07', 'PEMS08'], horizons=[-1], tags='survey'),
        datasets=('PEMS03', 'PEMS04', 'PEMS07', 'PEMS08'),
        sort_by=('PEMS03', 'MAE'),
        latex_bold_best=False,
        name_style='paper',
        default_format='excel',
        external_cites={'ARIMA': 'O-64', 'VAR': 'O-65', 'SVR': 'O-66'},
        duplicate_policy='mean',
    ),
    'v3': ComparisonConfig( # 个人主模型与基准模型对比示例。
        key='v3',
        title='V3 与公开基线',
        description='本地私有结果不随库分发，先筛公开基线再追加个人 CSV。',
        filters=dict(split='6:2:2', tags='2019', horizons=[-1], inLen=12, outLen=12,
                     models=['HL', 'LSTM', 'ASTGCN', 'DSTAGNN', 'DCRNN', 'STGCN', 'STGODE', 'RAST', 'BigST', 'STTN', 'STWave', 'AGCRN', 'DGCRN']),
        extra_csvs=(BASELINES_DIR / 'v3.csv',),
        datasets=('SD', 'GBA', 'GLA', 'CA'),
        sort_by=('SD', 'MAE'),
        duplicate_policy='mean',
    ),
}
