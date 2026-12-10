# Excel 输出相关通用函数（样式化 DataFrame 导出）
from math import isnan
from pathlib import Path
import re

from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, Side
from openpyxl.utils import get_column_letter
from pandas import DataFrame, isna

CITE_RE = re.compile(r'\\cite\{([^}]*)\}')

THIN = Side(style='thin')
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
HEADER_ALIGN = Alignment(horizontal='center', vertical='center')
BEST_FONT = Font(bold=True)
SECOND_FONT = Font(italic=True, underline='single')


def _add_border(cell, left=None, right=None, top=None, bottom=None):
    '''在保留现有边的前提下加指定边（openpyxl 的 Border 需整体赋值）。'''
    b = cell.border
    cell.border = Border(left=left or b.left, right=right or b.right,
                         top=top or b.top, bottom=bottom or b.bottom)


def _disp_width(s: str) -> int:
    '''显示宽度：ASCII 字符记 1，其余（中文等宽字符）记 2。'''
    return sum(1 if ord(ch) < 128 else 2 for ch in str(s))


def _to_num(v):
    '''单元格数值化：可转 float 且非 NaN 则返回 float，否则返回 None。'''
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if isnan(f) else f


def _clean_cite(cell, text: str) -> str:
    '''摘除文本中的 \\cite{T-xxx} 标记并写入单元格批注，返回清理后的正文。

    - 例：'STGCN \\cite{T-28}' -> 正文 'STGCN'，批注 'T-28'；
      无引用标记时正文原样返回、不加批注。
    - 一个单元格含多个标记时全部摘除、批注按出现顺序合并。
    '''
    keys = CITE_RE.findall(text)
    if not keys:
        return text
    cell.comment = Comment('\n'.join(keys), 'citation')
    return CITE_RE.sub('', text).strip()


def pdDataFrame2excel(df: DataFrame, path, index_header='model', best='min', second=True, number_format='0.000', width_pad=2, sheet_name='baselines', bold_index: set = None, *, row_labels: DataFrame = None, hidden_labels=()) -> Path:
    '''DataFrame 导出为样式化 Excel 表格，返回写入路径。

    - 双表头：MultiIndex 列渲染为两行——首行数据集名横向合并、次行 metric 名，
      左上角 index_header 纵向合并两行；单层列自动退化为单行表头。
    - 最优/次优：best='min'/'max'/None 指定方向，second 控制是否标注次优，
      并列时同值同待遇（最优加粗、次优下划线+斜体），非数值（如 '-'）跳过。
    - bold_index：索引值集合，命中的模型名（第一列）加粗（如 CCF-A 模型），其余保持常规字体。
    - 边框：模型列与各数据集分组之间加竖向分隔线（thin），整个表格外圈加边框（thin）；
      表头加粗居中 + 细边框。
    - 列宽自适应：按表头与单元格显示宽度（ASCII 记 1、中文记 2）取最大值加 padding。
    - 冻结前两行与首列，便于下拉浏览时表头与模型名可见。
    - 引用批注：正文中的 \\cite{T-xxx} 摘除后写为该单元格的 Excel 批注（内容为 T-xxx）。
    数值单元格写 float 并套用 number_format（如 '0.000' 对应 3 位小数），缺失写空单元格。
    - row_labels：可选的多列行标识 DataFrame，按唯一索引与 df 对齐；显示值允许重复，保留原标量类型且不参与最优/次优比较。省略时沿用单列索引。
    - hidden_labels：默认隐藏的行标识列名，例如运行编号；隐藏只影响展示，不删除数据。冻结到全部行标识列之后。
    '''
    if df.columns.nlevels > 2:
        raise ValueError(f'仅支持 1~2 层列索引，收到 {df.columns.nlevels} 层')
    if row_labels is None:
        labels = DataFrame({index_header: [str(idx) for idx in df.index]}, index=df.index)
    else:
        if not isinstance(row_labels, DataFrame) or not row_labels.shape[1]:
            raise ValueError('row_labels 必须为至少包含一列的 DataFrame')
        if not df.index.is_unique or not row_labels.index.is_unique or not row_labels.columns.is_unique:
            raise ValueError('指标与 row_labels 的行索引及标识列名必须唯一；显示值可以重复')
        if not df.index.isin(row_labels.index).all():
            raise ValueError('row_labels 缺少部分指标行的标识')
        labels = row_labels.reindex(df.index)
    hidden_labels = set(hidden_labels)
    if not hidden_labels.issubset(labels.columns):
        raise ValueError('hidden_labels 包含不存在的行标识列')
    label_count = labels.shape[1]
    data_column = label_count + 1
    multi = df.columns.nlevels == 2
    cols = list(df.columns)
    first_data_row = 3 if multi else 2
    decimals = len(number_format.partition('.')[2])

    wb = Workbook()
    ws = wb.active
    ws.title = sheet_name

    # ---- 表头（先写值后合并，合并区域的非左上角单元格是只读 MergedCell）----
    widths = {}
    merges = []
    for column, name in enumerate(labels.columns, start=1):
        cell = ws.cell(row=1, column=column, value=str(name))
        cell.data_type = 's'
        widths[column] = _disp_width(name)
        if multi:
            merges.append((1, column, 2, column))
    if multi:
        seg = 0
        for end in range(len(cols) + 1):
            if end == len(cols) or cols[end][0] != cols[seg][0]:
                if end - seg == 1:  # 单 metric 的组：组名纵向占两行
                    merges.append((1, seg + data_column, 2, seg + data_column))
                else:
                    merges.append((1, seg + data_column, 1, end + label_count))
                ws.cell(row=1, column=seg + data_column, value=cols[seg][0])
                for j in range(seg, end):
                    ws.cell(row=2, column=j + data_column, value=cols[j][1])
                    widths[j + data_column] = _disp_width(cols[j][1])
                seg = end
    else:
        for j, col in enumerate(cols):
            ws.cell(row=1, column=j + data_column, value=str(col))
            widths[j + data_column] = _disp_width(str(col))
    for r1, c1, r2, c2 in merges:
        ws.merge_cells(start_row=r1, start_column=c1, end_row=r2, end_column=c2)

    # ---- 数据 ----
    for offset, (idx, row) in enumerate(df.iterrows()):
        r = first_data_row + offset
        for c, value in enumerate(labels.iloc[offset], start=1):
            cell = ws.cell(row=r, column=c)
            if isna(value):
                cell.value = None
            elif isinstance(value, str):
                cell.value = _clean_cite(cell, value)
                cell.data_type = 's'
            else:
                cell.value = value
            widths[c] = max(widths[c], _disp_width('' if cell.value is None else cell.value))
        if bold_index and idx in bold_index:
            ws.cell(row=r, column=1).font = Font(bold=True)
        for c, col in enumerate(cols, start=data_column):
            v = _to_num(row[col])
            if v is None:
                cell = ws.cell(row=r, column=c)
                cell.value = _clean_cite(cell, '' if isna(row[col]) else str(row[col]))
            else:
                cell = ws.cell(row=r, column=c, value=v)
                cell.number_format = number_format
                widths[c] = max(widths.get(c, 0), _disp_width(f'{v:.{decimals}f}'))

    # ---- 最优 / 次优标注 ----
    if best is not None:
        for c, col in enumerate(cols, start=data_column):
            nums = [n for n in (_to_num(v) for v in df[col]) if n is not None]
            if not nums:
                continue
            uniq = sorted(set(nums), reverse=(best == 'max'))
            best_v, second_v = uniq[0], (uniq[1] if len(uniq) > 1 else None)
            for offset, v in enumerate(df[col]):
                n = _to_num(v)
                if n == best_v:
                    ws.cell(row=first_data_row + offset, column=c).font = BEST_FONT
                elif second and second_v is not None and n == second_v:
                    ws.cell(row=first_data_row + offset, column=c).font = SECOND_FONT

    # ---- 表头样式 / 边框 / 冻结 / 列宽 ----
    for r in range(1, first_data_row):
        for c in range(1, len(cols) + data_column):
            cell = ws.cell(row=r, column=c)
            cell.font = Font(bold=True)
            cell.alignment = HEADER_ALIGN
            cell.border = BORDER

    last_col = len(cols) + label_count
    last_row = first_data_row + len(df) - 1
    if multi:
        # 竖向分隔线：各组首列左侧，贯穿表头到表尾；首组左侧即 model 列与第一个数据集的分隔
        seg = 0
        for end in range(len(cols) + 1):
            if end == len(cols) or cols[end][0] != cols[seg][0]:
                for r in range(1, last_row + 1):
                    _add_border(ws.cell(row=r, column=seg + data_column), left=THIN)
                seg = end
    # 整个表格外圈边框
    for c in range(1, last_col + 1):
        _add_border(ws.cell(row=1, column=c), top=THIN)
        _add_border(ws.cell(row=last_row, column=c), bottom=THIN)
    for r in range(1, last_row + 1):
        _add_border(ws.cell(row=r, column=1), left=THIN)
        _add_border(ws.cell(row=r, column=last_col), right=THIN)

    ws.freeze_panes = f'{get_column_letter(data_column)}{first_data_row}'
    for c, w in widths.items():
        ws.column_dimensions[get_column_letter(c)].width = max(w + width_pad, 6)
    for column, name in enumerate(labels.columns, start=1):
        ws.column_dimensions[get_column_letter(column)].hidden = name in hidden_labels

    dest = Path(path)
    wb.save(dest)
    return dest
