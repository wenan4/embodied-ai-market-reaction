"""Write only aggregate tables and a standalone HTML report with embedded charts."""

from base64 import b64encode
from html import escape
from pathlib import Path
from string import Template

import pandas as pd

from market.charts import NOTICES

TITLES = {
    "audit": "公司样本与交易窗口核验",
    "demo": "模拟实验与算法验证",
    "preview": "文本特征与市场反应联调",
    "formal": "业务阶段与市场反应",
    "forest": "因果森林的样本外检验",
    "assisted": "业务进展与公告后的市场反应",
    "benchmark": "公告后三日，两组表现与市场均值相差多少？",
    "diagnostics": "预测三日超额收益和业务组别，模型比均值准多少？",
    "controls": "控制变量和特征筛选能改善两项预测吗？",
    "risk": "加入长期风险信息，三日超额收益能预测得更准吗？",
}
INTRO = {
    "risk": "同一次公告中，轮流留出整个行业，用其他行业的公司拟合模型。先固定逐日扣除沪深 300 的三日 CAR，再单独考察扣除市场和机器人板块波动后的阶段差。AI 辅助标签未经双人独立人工确认。结果仅反映这次公告中的条件关联，无法检验下一次公告的预测能力。",
    "controls": "用公告前的信息预测三日累计超额收益和验证交付概率。收益逐日扣除沪深 300 的涨跌。阶段采用 AI 辅助标签，未经双人独立人工确认。估计仅反映条件关联。",
    "diagnostics": "在同一次公告中，轮流留出部分公司，用其余公司的信息预测它们的三日累计超额收益和验证交付概率。收益已逐日扣除沪深 300 的涨跌。AI 辅助标签未经双人独立人工确认。",
    "benchmark": "三日持有收益按收盘价首尾计算。原研究的 CAR 把每天相对沪深 300 的收益差相加，二者计算方式不同。主题 ETF 持仓样本只代表本研究的选股范围。AI 辅助标签未经双人独立人工确认。",
    "assisted": "按半年报中的广义业务和人形项目分别分组，比较公告后三个交易日相对沪深 300 的累计超额收益。标签采用 AI 辅助裁定，未获双人独立人工确认。单次事件的组间关联不能证明因果关系。",
    "audit": "逐一核对原始日线、三季报日期和两项 ROE 校订。可用性仅反映数据完整性。",
    "demo": "全部公司和收益均为模拟生成。三日阶段差的总体均值设为 1.60 个百分点，人形直接相关企业的阶段差多 0.90 个百分点。此页仅用于检查分析流程。",
    "preview": "尚未合并人工阶段。仅用共同样本调试词频和 BGE 两个连续变量，结果不能作为研究结论。",
    "formal": "仅对已冻结的阶段 1 与阶段 2、3 做主比较。正值表示验证交付组收益较高。关联无法证明因果关系。",
    "forest": "v03 辅助分组尚未冻结。按规模和事前波动率细分企业，能否更准地预测三日累计超额收益的阶段差？正的相对改善表示森林优于统一斜率。反复分折使用同一批公司，只反映划分敏感性，不能证明因果关系。",
}


def report(
    folder: Path,
    mode: str,
    pictures: list[Path],
    tables: dict[str, pd.DataFrame],
    seed: int,
    counts: dict | None = None,
) -> tuple[Path, list[Path]]:
    outputs = [*pictures, *(p.with_suffix(".svg") for p in pictures)]
    images, links = [], []
    for i, path in enumerate(pictures):
        title = escape(path.stem)
        links.append(f'<a href="#fig{i}">{title}</a>')
        encoded = b64encode(path.read_bytes()).decode("ascii")
        image = f'<img alt="{title}" src="data:image/png;base64,{encoded}">'
        if mode in ("diagnostics", "controls", "risk"):
            image = (
                '<label class="zoom"><input type="checkbox"> 放大图表，左右滑动查看</label>'
                f'<div class="plot">{image}</div>'
            )
        images.append(f'<figure id="fig{i}">{image}</figure>')

    sections = []
    if counts and mode not in ("diagnostics", "controls", "risk"):
        totals = {k: v for k, v in counts.items() if isinstance(v, int)}
        tables = {"覆盖记录": pd.DataFrame([totals]), **tables}
    for name, table in tables.items():
        if table.empty:
            continue
        file = folder / f"{name}.csv"
        if mode == "diagnostics":
            # The two handoff schemas already carry a version. Preserve float precision.
            table.to_csv(file, index=False, encoding="utf-8-sig")
        else:
            table.assign(运行模式=NOTICES[mode]).to_csv(
                file, index=False, encoding="utf-8-sig", float_format="%.10g"
            )
        outputs.append(file)
        html = table.to_html(index=False, na_rep="—", border=0, float_format=lambda x: f"{x:.5g}")
        sections.append(
            f"<details><summary>{escape(name)} <span>{len(table)} 行</span></summary>"
            f'<div class="scroll">{html}</div></details>'
        )

    template = Template(Path(__file__).with_name("report.html").read_text(encoding="utf8"))
    extra_css = ""
    if mode == "assisted":
        from market.assisted_overview import overview

        images.insert(0, overview(tables))
        links.insert(0, '<a href="#overview">读数说明</a>')
    elif mode == "benchmark":
        from market.benchmark_charts import overview

        images.insert(0, overview(tables))
        links.insert(0, '<a href="#overview">读数说明</a>')
    elif mode in ("diagnostics", "controls", "risk"):
        if mode == "risk":
            from market.risk_charts import overview
        elif mode == "controls":
            from market.control_charts import overview
        else:
            from market.diagnostic_charts import overview

        extra_css = Path(__file__).with_name("diagnostics.css").read_text(encoding="utf8")
        if mode in ("controls", "risk"):
            extra_css += Path(__file__).with_name("controls.css").read_text(encoding="utf8")
        images.insert(0, overview(tables, seed))
        links.insert(0, '<a href="#overview">读数与主种子</a>')
    path = folder / "报告.html"
    path.write_text(
        template.substitute(
            title=TITLES[mode],
            mode=NOTICES[mode],
            intro=INTRO[mode],
            extra_css=extra_css,
            units=(
                "收益 RMSE 以百分点计，R²、Brier 和 AUC 保留原值。"
                if mode in ("diagnostics", "controls", "risk")
                else "收益差与区间以百分点计，"
            ),
            seed=seed,
            links="".join(links),
            plots="".join(images),
            tables="".join(sections),
        ),
        encoding="utf8",
    )
    return path, [path, *outputs]
