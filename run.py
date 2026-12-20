"""Unified entry point. Use 'python run.py --help' for the study workflow."""

import argparse
import subprocess
import sys
from pathlib import Path

from corpus import ROOT

DEFAULT_WORKSPACE = ROOT / "private/market/v2"
DEFAULT_DELIVERY = ROOT / "03_数据与程序/文本交付/v01"


def parse_args(argv):
    parser = argparse.ArgumentParser(description="具身智能业务披露与市场反应")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("text", help="转交 A 的 run_text.py，详见 text --help")
    commands.add_parser("check", help="核对 A 的公开联调数据，详见 check --help")
    fetch = commands.add_parser(
        "fetch-controls", help="按公开 v2 清单联网补采截止日估值、成交量与三季报"
    )
    fetch.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    history = commands.add_parser(
        "fetch-history", help="按公开 v2 清单联网补采长期日线、沪深 300 和中证机器人指数"
    )
    history.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    compare = commands.add_parser("verify-text", help="用本机检索缓存核对 A 的语义特征与入选段落")
    compare.add_argument("--delivery", type=Path, default=DEFAULT_DELIVERY)
    compare.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    reference = compare.add_mutually_exclusive_group()
    reference.add_argument("--labels", type=Path, help="可选，带人工冻结证据的交付目录")
    reference.add_argument("--assisted-labels", type=Path, help="仅与 v04-ai 辅助判读对照")
    compare.add_argument("--seal", help="与 --assisted-labels 同用的冻结清单摘要")
    review = commands.add_parser("review", help="生成本地 D 表及只读盲标索引")
    review.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    review.add_argument("--delivery", type=Path, default=DEFAULT_DELIVERY)
    review.add_argument("--previous", type=Path, help="本人旧版 D_公司标注.csv")
    for command, help_text in [
        ("prepare", "从本地包构建独立 v2 快照并核验"),
        ("audit", "复核已有 v2 快照，不拟合模型"),
        ("preview", "仅用连续特征联调，不读取人工标注"),
        ("forest", "仅对 v03 辅助表做因果森林试算，保持未冻结状态"),
        ("assisted", "核对 v04-ai 冻结清单，独立分析广义与人形项目阶段"),
        ("benchmark", "对照三日持有收益、沪深 300、样本等权均值与同行均值"),
        ("diagnostics", "比较三日 CAR 和业务组别的折外预测、训练折均值及特征消融"),
        ("controls", "整行业分折，比较控制变量、特征筛选和两项预测分别选模的表现"),
        ("risk", "固定三日 CAR 比较长期风险特征和稳健预测，另做收益基准敏感性检验"),
        ("formal", "核验证据及冻结状态后进行正式分析"),
        ("demo", "用合成数据验证全部图表和模型"),
    ]:
        p = commands.add_parser(command, help=help_text, description=help_text)
        p.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE, help="本地工作目录")
        p.add_argument("--tables-only", action="store_true", help="跳过绘图，仍导出表格和 HTML")
        if command != "demo":
            p.add_argument(
                "--delivery", type=Path, default=DEFAULT_DELIVERY, help="公开联调数据目录"
            )
            p.add_argument("--compare-v1", type=Path, help="原 600 家数据包，核对历史口径")
        if command == "prepare":
            p.add_argument("--source", type=Path, required=True, help="原数据包或完整 v2 输入目录")
            p.add_argument("--extra", type=Path, help="按相同结构补充的文件，只填缺失")
            p.add_argument("--fetch-missing", action="store_true", help="联网补采缺少的快照记录")
        if command == "formal":
            p.add_argument(
                "--labels", type=Path, required=True, help="含文本特征和阶段标签的私有交付目录"
            )
        if command in ("assisted", "benchmark", "diagnostics", "controls", "risk"):
            p.add_argument("--labels", type=Path, required=True, help="v04-ai 私有冻结目录")
            p.add_argument("--seal", required=True, help="冻结时另行记录的 SHA256.json 文件摘要")
        if command == "forest":
            p.add_argument(
                "--auxiliary",
                type=Path,
                required=True,
                help="v03 含人形机器人相关性的完整辅助分析 CSV",
            )
        if command in ("forest", "assisted"):
            p.add_argument("--repeats", type=int, default=50, help="森林连续分折种子个数，默认 50")
        if command in ("controls", "risk"):
            p.add_argument(
                "--supplement", type=Path, help="可选，fetch-controls 保存的本地补充目录"
            )
        if command in ("diagnostics", "controls", "risk"):
            p.add_argument(
                "--repeats", type=int, default=20, help="辅助预测连续分折种子个数，默认 20"
            )
        if command not in ("prepare", "audit"):
            p.add_argument("--seed", type=int, default=20261117)
        if command in ("demo", "formal", "assisted"):
            p.add_argument(
                "--skip-forest", action="store_true", help="跳过可选因果森林，仍保留随机森林 DML"
            )
    return parser.parse_args(argv)


def dispatch(options):
    if options.command == "fetch-history":
        from market.price_history import collect

        collect(options.workspace / "history")
        return
    if options.command == "fetch-controls":
        from market.supplement import collect

        collect(options.workspace / "supplement")
        return
    if options.command == "verify-text":
        from market.reproduction import compare_text

        compare_text(
            options.workspace,
            options.delivery,
            options.labels,
            assisted_labels=options.assisted_labels,
            seal=options.seal,
        )
        return
    if options.command == "review":
        from market.blind import build

        build(options.workspace, options.delivery, options.previous)
        return
    from market.pipeline import execute

    execute(options)


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    scripts = {"text": "run_text.py", "check": "check_delivery.py"}
    if args and args[0] in scripts:
        return subprocess.call([sys.executable, str(ROOT / scripts[args[0]]), *args[1:]])
    options = parse_args(args)
    try:
        dispatch(options)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        raise SystemExit(f"运行中止：{exc}") from exc
    return 0


if __name__ == "__main__":
    sys.exit(main())
