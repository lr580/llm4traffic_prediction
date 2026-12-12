"""命名对比配置与通用取数、排表、导出；导入模块不读结果文件或写文件。"""
from __future__ import annotations

import json
import math

from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import NoReturn

import pandas as pd

from .baselines.citations import CitationHandler
from .baselines.results import Paper, Result, Results
from .evaluation import EvaluateResult
from .common import bold_column_min_in_latex_table, pdDataFrame2excel, pdDataFrame2str


JSON_SCHEMA = 'llm_tfp.comparison'
JSON_SCHEMA_VERSION = 1
JSON_UNITS = {'mae': 'target', 'mape': 'percent', 'rmse': 'target'}


def _reject_json_constant(value) -> NoReturn:
    """拒绝 JSON 标准之外的 NaN、Infinity 常量。"""
    raise ValueError('JSON 不支持非标准数值常量：' + value)


@dataclass(frozen=True)
class ComparisonConfig:
    """取预设或覆盖字段，都会深拷贝内部容器。"""

    key: str
    """ 稳定名称，用于预设查找和默认导出文件名，不含路径分隔符。 """
    title: str = ''
    """ 展示标题；空字符串表示沿用 key。 """
    description: str = ''
    """ 比较范围及解释限制，可为空。 """
    filters: dict = field(default_factory=lambda: {'split': '6:2:2', 'horizons': [-1]})
    """ 基准结果的筛选条件，沿用 Results.flit 的字段。 """
    datasets: tuple[str, ...] = ()
    """ 展示的数据集及顺序；空元组表示展示筛选后全部数据集。 """
    sort_by: tuple[str, str] | None = None
    """ 排序列，例如 ('SD', 'MAE')；None 表示沿用视图顺序。 """
    ascending: bool = False
    """ 是否升序排列；默认 False，与原三个场景的降序一致。 """
    extra_csvs: tuple[Path, ...] = ()
    """ 筛选基础结果后追加的 CSV，通常是用户自己的主模型结果；路径相对于调用时的工作目录。 """
    name_style: str = 'plain'
    """ 模型名格式：plain、cite 或 paper，分别表示原名、引用、论文信息及引用。 """
    aliases: dict[str, str] = field(default_factory=dict)
    """ 在展示时，模型名可以重映射为其他展示名。映射字典为 {模型名: 展示名} """
    external_cites: dict[str, str] = field(default_factory=dict)
    """ 额外提供的模型引用键。 """
    default_format: str = 'df'
    """ 默认导出格式：df、latex、excel 或 json。 """
    latex_bold_best: bool = True
    """ 是否在 LaTeX 中加粗每列最小值，不改变 Excel 的原有样式规则。 """
    duplicate_policy: str = 'error'
    """ 同模型、同数据集的多条结果如何排表：error 拒绝，mean 显式求均值。 """

    def __post_init__(self) -> None:
        """尽早检查配置，并将外部传入的可变容器与模板隔离。"""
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
        """生成可由 JSON 保存的独立字典，不携带运行结果或函数。"""
        data = asdict(self)
        data['datasets'] = list(self.datasets)
        data['sort_by'] = list(self.sort_by) if self.sort_by is not None else None
        data['extra_csvs'] = [str(path) for path in self.extra_csvs]
        if data['filters'].get('year_range') is not None:
            data['filters']['year_range'] = list(data['filters']['year_range'])
        return data

    @classmethod
    def from_dict(cls, data: dict, *, base_dir: str | Path | None = None) -> ComparisonConfig:
        """校验保存的配置；提供 base_dir 时，以它解析附加文件的相对路径。"""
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
        """覆盖顶层字段并返回新配置；filters 等映射整体替换。"""
        data = self.to_dict()
        data.update(deepcopy(changes))
        return type(self).from_dict(data)


class Comparison:
    """用于执行对比配置，得到对比结果。数据首次用到才计算并缓存，每次返回的都是副本。"""

    def __init__(self, config: ComparisonConfig, results: Results | None = None) -> None:
        """显式传入 Results 时将其作为基础来源；None 才加载库内公开基准。"""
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
        """按配置筛选基础来源并追加 CSV，得到保留原模型名的干净结果副本；首次计算后缓存。"""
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
        """在副本上渲染名称，同时保留与每条结果对应的原始论文元数据。"""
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
        """按相同配置排表；重复项在渲染后检查，避免展示别名碰撞后无意求均值。"""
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
        """将同一份 DataFrame 转为 LaTeX，沿用原最优值加粗和缺项显示。"""
        text = pdDataFrame2str(self.build_table(), prefix='')
        if self.config.latex_bold_best:
            text = bold_column_min_in_latex_table(text)
        return text.replace('nan', '-')

    def _view_dict(self) -> dict:
        """导出可直接排表的矩阵，缺失单元格使用标准 JSON 的 null。"""
        frame = self.build_table()
        values = frame.astype(object).where(frame.notna(), None).values.tolist()
        return {'columns': [list(column) for column in frame.columns], 'rows': [{'model': str(model), 'values': row} for model, row in zip(frame.index, values)]}

    def to_dict(self) -> dict:
        """生成独立对比快照，保留原始记录、配置、来源、展示名与矩阵。"""
        results = self.prepare_results()
        displayed, _ = self._display()
        records = results.to_dataframe()
        records = records.astype(object).where(records.notna(), None).to_dict('records')
        display_names = {raw.model: rendered.model for raw, rendered in zip(results, displayed)}
        papers = {result.model: asdict(self._paper_meta.get(result.model, Paper(result.model))) for result in results}
        return {'schema': JSON_SCHEMA, 'schema_version': JSON_SCHEMA_VERSION, 'units': dict(JSON_UNITS), 'config': self.config.to_dict(), 'results': records, 'display_names': display_names, 'papers': papers, 'view': self._view_dict()}

    def to_json(self, *, indent: int | None = 2) -> str:
        """返回标准 JSON 文本；MAPE 使用结果库的百分数单位，禁止无穷值。"""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent, allow_nan=False)

    @classmethod
    def from_dict(cls, data: dict) -> Comparison:
        """恢复快照中的结果，不重新筛选、不读附加 CSV，也不更新论文信息。"""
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
        """从 UTF-8 JSON 文件恢复快照，拒绝非标准 NaN/Infinity 常量。"""
        data = json.loads(Path(path).read_text(encoding='utf-8-sig'), parse_constant=_reject_json_constant)
        return cls.from_dict(data)


    def export(self, path: str | Path | None = None, *, format: str | None = None) -> Path:
        """把当前对比结果按指定格式写成文件，返回文件路径；仅 Excel 分支会加载 openpyxl。"""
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


BASELINES_DIR = Path(__file__).resolve().parent / 'baselines'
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
