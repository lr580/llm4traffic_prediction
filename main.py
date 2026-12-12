'''项目入口：查看基准模型结果并导出 LaTeX 对比表（从仓库根目录运行）。

    python main.py                                  # 默认 LargeST，导出 LargeST_view.xlsx
    python main.py --format df                      # 覆盖场景配置，打印 DataFrame
    python main.py --format latex                   # 输出 LaTeX 表格行
    python main.py --format excel --output table.xlsx
    python main.py --case PEMS0x --name-style plain  # 不渲染模型名
    python main.py --ccf-a --year 2025 2026        # 只保留 CCF-A 且 2025~2026 年发表的模型
    python main.py --name-style paper --format latex  # 模型名渲染为 Model (VENUE YEAR) + 引用键
'''
from __future__ import annotations

import argparse
from pathlib import Path

from utils.baselines.comparison import Comparison, COMPARISON_CONFIGS


def run_baseline_view(case: str, fmt: str = None, output: str = '-', ccf_a: bool = False, year_range: tuple = None, name_style: str = None) -> str:
    """执行命名对比并沿用命令行的打印、文件名及返回文本约定。

    case 从 COMPARISON_CONFIGS 选择；fmt、name_style 为 None 时使用配置默认值。
    ccf_a 和 year_range 只覆盖基础来源筛选，附加 CSV 仍在筛选后追加；不会修改全局预设。
    output='-' 时，df、latex、json 打印文本，excel 写当前目录下的 {case}_view.xlsx；其他路径写入指定文件并打印路径。
    返回生成的表格、LaTeX 或 JSON 文本；即使 Excel 已写文件，返回值仍是表格文本。库内静默调用请直接使用 Comparison。
    """
    config = COMPARISON_CONFIGS[case].with_overrides()
    filters = dict(config.filters)
    if ccf_a:
        filters['ccf'] = ['A']
    if year_range is not None:
        filters['year_range'] = year_range
    config = config.with_overrides(filters=filters, name_style=name_style or config.name_style)
    comparison = Comparison(config)
    fmt = fmt or config.default_format
    if fmt not in ('df', 'latex', 'excel', 'json'):
        raise ValueError('format 必须是 df、latex、excel 或 json')
    text = comparison.to_json() if fmt == 'json' else comparison.to_latex() if fmt == 'latex' else str(comparison.build_table())
    if fmt == 'excel':
        destination = comparison.export(None if output == '-' else output, format=fmt)
        print(f'已写入 {destination}')
    elif output == '-':
        print(text)
    else:
        destination = comparison.export(output, format=fmt)
        print(f'已写入 {destination}')
    return text


def main(argv=None):
    """解析命令行参数并调用 run_baseline_view()。

    argv 为参数列表，None 表示读取进程命令行；--case 选择配置，--format 和论文筛选参数临时覆盖本次运行。
    参数取值由 argparse 校验，输出路径、打印和格式默认值由 run_baseline_view() 处理。
    """
    parser = argparse.ArgumentParser(description='查看基准模型结果并导出 LaTeX 对比表')
    parser.add_argument('--case', choices=list(COMPARISON_CONFIGS), default='LargeST', help='结果场景，默认 LargeST')
    parser.add_argument('--format', choices=['df', 'latex', 'excel', 'json'], default=None, help='默认采用场景配置；df 打印 DataFrame，latex 输出表格行，excel 导出样式化工作簿，json 导出可复用快照')
    parser.add_argument('--output', default='-', help='输出文件；- 表示标准输出，Excel 默认写 {场景}_view.xlsx')
    parser.add_argument('--ccf-a', action='store_true', help='只保留发表于 CCF-A 的论文对应的基线模型')
    parser.add_argument('--year', nargs=2, type=int, metavar=('START', 'END'), default=None, help='只保留指定发表年份区间的基线模型')
    parser.add_argument('--name-style', dest='name_style', choices=['plain', 'cite', 'paper'], default=None, help='模型名格式：plain 原名，cite 引用，paper 论文信息及引用')
    args = parser.parse_args(argv)
    run_baseline_view(args.case, args.format, args.output, ccf_a=args.ccf_a, year_range=tuple(args.year) if args.year else None, name_style=args.name_style)


if __name__ == '__main__':
    main()
