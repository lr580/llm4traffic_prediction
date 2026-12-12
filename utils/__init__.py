"""交通预测结果库的公共接口；安装后使用 llm_tfp 导入。"""

from importlib import import_module

__version__ = '0.1.0'
__all__ = ['EvaluateResult', 'Result', 'Results', 'Paper', 'CitationHandler', 'pdDataFrame2excel', 'ComparisonConfig', 'Comparison', 'COMPARISON_CONFIGS']
_EXPORTS = {
    'ComparisonConfig': '.baselines.comparison',
    'Comparison': '.baselines.comparison',
    'COMPARISON_CONFIGS': '.baselines.comparison',

    'EvaluateResult': '.evaluation',
    'Result': '.baselines.results',
    'Results': '.baselines.results',
    'Paper': '.baselines.results',
    'CitationHandler': '.baselines.citations',
    'pdDataFrame2excel': '.common',
}


def __getattr__(name):
    """按需加载结果功能，普通导入不触发训练依赖或网络请求。"""
    if name not in _EXPORTS:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
