"""Print-friendly figures. All inputs are aggregates; no individual markers or tooltips."""

from collections.abc import Iterable
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from market.relevance import DIFFERENCE
from market.samples import DELIVERY, DIRECT, GROUPS, KEYWORD, PRIMARY, SEMANTIC

NAVY = "#142F46"
TEAL = "#007F79"
RUST = "#BA512B"
SLATE = "#496478"
PALE = "#DCE5EA"
MINT = "#E7F4F1"
BLUE = "#3D66A0"
NOTICES = {
    "preview": "联调数据  /  仅供核验，勿作论文结论",
    "demo": "模拟数据  /  仅验证方法",
    "formal": "已核验人工裁定  /  条件关联",
    "forest": "v03 辅助试算  /  标签未冻结",
    "assisted": "v04-ai   /   AI 辅助冻结   ·   条件关联",
    "benchmark": "v04-ai   /   AI 辅助冻结   ·   基准对照",
    "diagnostics": "v04-ai   /   AI 辅助冻结   ·   折外预测",
    "controls": "v04-ai   /   AI 辅助冻结   ·   整行业留出",
    "risk": "v04-ai   /   AI 辅助冻结   ·   风险调整实验",
    "assisted_forest": "v04-ai   /   AI 辅助冻结   ·   森林探索",
    "audit": "样本核验  /  不含个股收益",
}


def chinese_font() -> str:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for font in (
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "PingFang SC",
        "WenQuanYi Zen Hei",
        "SimHei",
        "Arial Unicode MS",
    ):
        if font in installed:
            return font
    raise RuntimeError("未发现中文字体，请安装 Noto Sans CJK SC 或微软雅黑后重试")


def sheet(mode: str, title: str, subtitle: str, footnote: str) -> Figure:
    fig = Figure(figsize=(12.8, 7.2), facecolor="white")
    fig.text(0.065, 0.928, "具身智能业务披露与市场反应", color=TEAL, weight="bold", size=12)
    fig.text(
        0.935,
        0.928,
        NOTICES[mode],
        ha="right",
        color=RUST if mode in {"preview", "demo", "forest"} else SLATE,
        size=11,
    )
    fig.text(0.065, 0.826, title, size=24, color=NAVY, weight="bold")
    fig.text(0.065, 0.767, subtitle, size=12, color=SLATE)
    fig.add_artist(mpl.lines.Line2D([0.065, 0.935], [0.105, 0.105], lw=0.9, color=PALE))
    fig.text(0.065, 0.052, footnote, size=10, color=SLATE)
    return fig


def model_charts(models: pd.DataFrame, mode: str):
    """Yield only comparisons supported by the available sample."""
    if models.empty:
        return
    main = models[models["口径"].eq("主窗口")]
    stage = main[main["研究"].eq(PRIMARY)]
    if not stage.empty:
        yield (
            "业务阶段",
            interval_chart(
                stage,
                mode,
                "验证交付组与研发组的三日收益差",
                "正值表示验证交付组累计超额收益更高。虚线表示两组没有差异。",
                [f"{r.模型}   ·   {r.样本量} 家" for r in stage.itertuples()],
                [TEAL if name.startswith("DML") else BLUE for name in stage["模型"]],
                "点为估计值，线段为 95% 置信区间。OLS 采用 HC3，DML 采用交叉拟合正交得分，结果仅描述关联。",
            ),
        )
    text = main[
        main["研究"].isin([KEYWORD, SEMANTIC])
        & main["模型"].isin(["OLS · 完整", "DML · 正则化", "DML · 随机森林"])
    ]
    if not text.empty:
        yield (
            "叙事强度",
            interval_chart(
                text,
                mode,
                "文本特征与三日累计超额收益",
                f"同一批 {int(text['样本量'].iloc[0])} 家公司。分别估计两种特征提高一个样本标准差时对应的收益差。",
                [
                    f"{'词频' if r.研究 == KEYWORD else '语义'}  /  {r.模型}"
                    for r in text.itertuples()
                ],
                [BLUE if study == KEYWORD else TEAL for study in text["研究"]],
                "虚线表示零差异。词频按每万字符计算，语义强度取最相关三段的平均余弦相似度。连续特征不代表实际业务阶段。",
            ),
        )
    for study in [PRIMARY] if not stage.empty else [SEMANTIC]:
        dynamic = models[
            models["研究"].eq(study)
            & models["口径"].isin(["共同样本", "公告前"])
            & models["模型"].eq("DML · 正则化")
        ]
        if not dynamic.empty:
            prefix = "两组" if study == PRIMARY else "语义强度对应的"
            yield (
                "不同窗口",
                interval_chart(
                    dynamic,
                    mode,
                    f"{prefix}收益差在不同窗口的表现",
                    "采用正则化 DML。公告前窗口单独估计，公告后窗口统一使用完整的 20 日样本。",
                    [
                        f"{r.窗口.removesuffix('CAR')}   ·   {r.样本量} 家"
                        for r in dynamic.itertuples()
                    ],
                    [RUST if scope == "公告前" else TEAL for scope in dynamic["口径"]],
                    "各区间为逐项 95% 置信区间，未做同时推断。多重比较的 Holm 校正 p 值见模型对照表。",
                ),
            )


def scope_charts(tables, mode, *, include_direct=True):
    models = tables["模型对照"]
    if include_direct and not models.empty:
        main = models[
            models["口径"].eq("主窗口")
            & models["研究"].isin([PRIMARY, DIRECT])
            & models["模型"].isin(["均值差", "OLS · 完整", "DML · 正则化"])
        ]
        if main["研究"].nunique() == 2:
            yield (
                "人形直接相关",
                interval_chart(
                    main,
                    mode,
                    "限定人形机器人直接相关企业后，阶段差有多大？",
                    "广义样本与直接相关子样本分别估计。比较方向均为验证交付组减研发组。",
                    [
                        f"{'直接' if r.研究 == DIRECT else '广义'} / {r.模型}  ·  {r.样本量} 家"
                        for r in main.itertuples()
                    ],
                    [BLUE if s == PRIMARY else TEAL for s in main["研究"]],
                    "直接相关按公司筛选。两批样本有重叠，不能通过两条区间是否相交判断阶段差是否不同。",
                ),
            )
    effects = tables["范围异质性"]
    if "估计值" not in effects:
        return
    valid = effects.dropna(subset=["估计值"])
    if valid.empty:
        return
    n = valid["样本量"].iloc[0]
    yield (
        "范围异质性",
        interval_chart(
            valid,
            mode,
            "直接相关与其他具身智能企业的三日收益差异",
            f"仅含相关性明确、控制项完整的 {n} 家公司。收益差与阶段差之差均按直接相关企业减其他企业计算。",
            [
                f"{'收益差' if r.比较 == DIFFERENCE else '阶段差之差'}  /  {r.模型}"
                for r in valid.itertuples()
            ],
            [BLUE if q == DIFFERENCE else TEAL for q in valid["比较"]],
            "阶段差指验证交付组减研发组。阶段差之差来自交互项，区间采用 HC3。探索性结果不能证明市场反应沿产业链扩散。",
        ),
    )


def sensitivity_charts(tables, mode):
    models = tables["模型对照"]
    if models.empty:
        return
    main = models[
        models["口径"].eq("主窗口")
        & models["研究"].isin([PRIMARY, DELIVERY])
        & models["模型"].isin(["均值差", "OLS · 完整", "DML · 正则化"])
    ]
    if main["研究"].nunique() == 2:
        yield (
            "严格交付",
            interval_chart(
                main,
                mode,
                "收紧交付标准后，三日收益差如何变化？",
                "两种口径均与研发组比较。严格口径仅纳入有明确订单、交付或销售证据的阶段 3 公司。",
                [
                    f"{'严格' if r.研究 == DELIVERY else '主比较'}  /  {r.模型}"
                    for r in main.itertuples()
                ],
                [BLUE if s == PRIMARY else TEAL for s in main["研究"]],
                "两种比较的样本构成不同。估计差值不能解释为同一公司从验证转入交付后的收益变化。",
            ),
        )
    effects = tables["异质性"]
    if "估计值" not in effects:
        return
    for study, part in effects.dropna(subset=["估计值"]).groupby("研究", sort=False):
        yield (
            study + "分层",
            interval_chart(
                part,
                mode,
                f"{study}与收益的关联是否因公司特征而异？",
                "按训练集的中位数将留出公司分层，图中显示留出样本的残差回归结果。",
                [f"{r.维度}  /  {r.分层}   ·   {r.样本量} 家" for r in part.itertuples()],
                [BLUE if s == "低" else TEAL for s in part["分层"]],
                "森林预测来自外层交叉拟合。区间仅作探索性描述，不代表组间差异检验或公司级因果效应。",
            ),
        )


def study_charts(mode: str, tables: dict, counts: dict | None):
    if counts:
        yield "样本核验", sample_chart(counts)
    if tables:
        if not tables["事件路径"].empty:
            yield "事件路径", path_chart(tables["事件路径"], mode)
        yield from model_charts(tables["模型对照"], mode)
        yield from scope_charts(tables, mode)
        yield from sensitivity_charts(tables, mode)
        if not tables["倾向分布"].empty:
            yield "倾向分布", support_chart(tables["倾向分布"], mode)


def render(folder: Path, figures: Iterable[tuple[str, Figure]]) -> list[Path]:
    """Build the supplied figures lazily inside a single, scoped font configuration."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    with mpl.rc_context(
        {
            "font.family": chinese_font(),
            "axes.unicode_minus": False,
            "svg.fonttype": "path",
            "svg.hashsalt": "market-v2",
            "text.color": NAVY,
        }
    ):
        for name, fig in figures:
            fig.savefig(folder / f"{name}.png", dpi=160)
            fig.savefig(folder / f"{name}.svg", metadata={"Date": None})
            paths.append(folder / f"{name}.png")
    return paths


def axes(fig, bounds, grid="y"):
    ax = fig.add_axes(bounds)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=10, colors=SLATE, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=PALE, linewidth=0.75)
    return ax


def sample_chart(c: dict) -> Figure:
    n, usable, long = c["候选"], c["主表可用"], c["主表且20日完整"]
    fig = sheet(
        "audit",
        "从候选公司到可比样本",
        "以公司为单位逐项核验。主表还需与冻结后的业务阶段匹配，才能进入组间比较。",
        "样本 v2    /    主窗口为 11 月 17–19 日，20 日窗口截至 12 月 14 日。所有窗口均按沪深 300 交易日对齐。",
    )
    fig.text(0.065, 0.55, f"{usable:,}", size=56, weight="bold", color=TEAL)
    fig.text(0.065, 0.477, "家通过主表检查", size=16, weight="bold", color=NAVY)
    fig.text(0.065, 0.416, f"占 {n} 家候选公司的 {usable / n:.1%}", size=12, color=SLATE)
    fig.text(0.065, 0.275, f"{long} 家", size=22, weight="bold", color=NAVY)
    fig.text(0.065, 0.214, "同时具备完整的 20 日行情", size=12, color=SLATE)
    fig.add_artist(mpl.lines.Line2D([0.37, 0.37], [0.19, 0.672], color=PALE, lw=1))
    fig.text(0.425, 0.63, f"未进入主表的 {n - usable} 家公司", color=NAVY, weight="bold", size=15)
    labels = {
        "复权待核": "仅复权待核",
        "三季报日期晚于截止日": "仅财报逾期",
        "复权待核、三季报日期晚于截止日": "两项均未通过",
    }
    reasons = list(c["排除"].items())
    ax = axes(fig, [0.575, 0.335, 0.3, 0.247], "x")
    ys = np.arange(len(reasons))
    values = [v for _, v in reasons]
    ax.barh(ys, values, color=[BLUE if i == 0 else "#86A6BF" for i in ys], height=0.42)
    ax.set_yticks(ys, [labels.get(k, k) for k, _ in reasons], fontsize=12, color=NAVY)
    ax.set_xticks([])
    ax.set_xlim(0, max(values, default=1) * 1.03)
    ax.invert_yaxis()
    for i, value in enumerate(values):
        ax.text(
            1.15,
            i,
            str(value),
            va="center",
            ha="right",
            color=NAVY,
            size=13,
            weight="bold",
            transform=ax.get_yaxis_transform(),
        )
    fig.text(
        0.425,
        0.23,
        f"另有 {usable - long} 家缺少完整 20 日窗口，仅从长窗口比较中剔除。",
        size=11,
        color=SLATE,
    )
    fig.text(
        0.425,
        0.176,
        f"按三季报原文校订 {c['ROE校订']} 家 ROE，原始值单独保留。",
        size=11,
        color=SLATE,
    )
    return fig


def interval_chart(
    data: pd.DataFrame,
    mode: str,
    title: str,
    subtitle: str,
    labels: list[str],
    colors: list[str],
    footnote: str,
    *,
    heading: str = "估计值    [95% 置信区间]",
) -> Figure:
    fig = sheet(mode, title, subtitle, footnote)
    ax = axes(fig, [0.315, 0.225, 0.375, 0.46], "x")
    ax.axvline(0, lw=1.15, color="#7B8D99", ls="--", zorder=1)
    ax.set_yticks([])
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlabel("差值（百分点）", color=SLATE, labelpad=7, size=10)
    ax.margins(x=0.12)
    fig.text(0.065, 0.695, "比较项", size=10, color=SLATE)
    fig.text(0.935, 0.695, heading, size=10, color=SLATE, ha="right")
    for i, (_, row) in enumerate(data.iterrows()):
        color = colors[i]
        y = 0.685 - 0.46 * (i + 0.6) / (len(labels) + 0.2)
        value, low, high = row["估计值"], row["下限"], row["上限"]
        ax.plot([low, high], [i, i], color=color, lw=2.1, solid_capstyle="round")
        ax.scatter(value, i, color=color, s=72, linewidths=1, edgecolors="white", zorder=3)
        fig.text(0.065, y, labels[i], size=11.2, va="center", color=NAVY)
        fig.text(
            0.935,
            y,
            f"{signed(value)}    [{signed(low)},  {signed(high)}]",
            size=11.2,
            ha="right",
            va="center",
            color=color,
            weight="bold",
        )
    return fig


def signed(number: float) -> str:
    """Keep small non-zero bounds from rounding to signed zero."""
    if number == 0:
        return "0.00"
    if abs(number) < 0.0005:
        return f"{number:+.1e}"
    return f"{number:+.3f}" if abs(number) < 0.005 else f"{number:+.2f}"


def path_chart(path: pd.DataFrame, mode: str) -> Figure:
    fig = sheet(
        mode,
        "公告后 20 个交易日的累计超额收益",
        "同一批公司从 11 月 16 日收盘起算，阴影标出公告后的前三个交易日。",
        "每条曲线为组内公司等权均值。沿用完整 20 日共同样本，可能与主窗口全样本的估计不同。",
    )
    ax = axes(fig, [0.11, 0.215, 0.8, 0.40])
    ax.axvspan(0, 3, color=MINT, zorder=0)
    ax.axhline(0, lw=1, color="#87A0B1")
    for group, color, line in zip(GROUPS[::-1], [TEAL, RUST], ["-", "--"]):
        values = np.r_[0, path[group]]
        ax.plot(
            np.arange(21),
            values,
            color=color,
            linewidth=2.6,
            ls=line,
            label=f"{group}   {path[group + '样本量'].iloc[0]} 家",
        )
        ax.scatter([3, 20], values[[3, 20]], color=color, edgecolors="white", s=58, zorder=4)
    ax.set_xlim(0, 20.25)
    ax.set_xticks([0, 1, 3, 5, 10, 15, 20], ["基准", "1", "3", "5", "10", "15", "20"])
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlabel("公告后交易日", color=SLATE, size=10, labelpad=7)
    fig.text(0.09, 0.68, "累计超额收益（百分点）", color=SLATE, size=11)
    ax.legend(loc="lower right", bbox_to_anchor=(1.02, 1.075), ncol=2, frameon=False, fontsize=11)
    return fig


def support_chart(table: pd.DataFrame, mode: str) -> Figure:
    fig = sheet(
        mode,
        "两组公司在倾向得分上有多大重叠？",
        "比较两种学习器的样本外预测。每个色块对应宽度为 0.1 的概率区间。",
        "倾向得分越接近 0 或 1，可比公司越少。面积按组内人数归一化，预测仅用于模型诊断。",
    )
    groups = list(table.groupby("模型", sort=False))
    upper = 1.08 * max(part[g].max() / part[g].sum() for _, part in groups for g in GROUPS)
    for i, (name, part) in enumerate(groups):
        ax = axes(fig, [0.105 + 0.458 * i, 0.22, 0.355, 0.385])
        positions = part["下界"].to_numpy() + 0.05
        for g, color, shift in zip(GROUPS, [RUST, TEAL], [-0.021, 0.021]):
            ax.bar(positions + shift, part[g] / part[g].sum(), width=0.039, color=color, label=g)
        ax.set_title(name, loc="left", fontsize=13, color=NAVY, pad=14, weight="bold")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, upper)
        ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
        ax.set_xlabel("验证交付组预测概率", color=SLATE, fontsize=10, labelpad=6)
        if i == 0:
            handles, labels = ax.get_legend_handles_labels()
            fig.legend(
                handles, labels, loc="center", bbox_to_anchor=(0.78, 0.712), ncol=2, frameon=False
            )
    return fig
