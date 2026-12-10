from .log import *
from .tex import *


def pdDataFrame2excel(*args, **kwargs):
    """仅导出 Excel 时加载 openpyxl，CSV 与 LaTeX 不依赖该可选包。"""
    from .excel import pdDataFrame2excel as export
    return export(*args, **kwargs)
