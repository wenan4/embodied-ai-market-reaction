"""Comparison plots for the paired controls experiment. No company-level inputs."""

import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from market import controls as study
from market import dml, nuisance
from market.charts import BLUE, MINT, NAVY, RUST, SLATE, TEAL, axes, interval_chart, sheet


def _color(label):
    if label == nuisance.BLOCKS:
        return RUST
    if label == study.MEAN:
        return SLATE
    if label == study.BASE:
        return TEAL
    if "·" in label:
        return NAVY
    return RUST if label == study.FULL else BLUE


def _table(frame):
    return (
        '<div class="scroll">'
        + frame.to_html(index=False, na_rep="—", border=0, float_format=lambda v: f"{v:.4f}")
        + "</div>"
    )


def _comparison(summary, first):
    """Describe paired wins only where both models produced an out-of-fold prediction."""
    label = f"{study.FULL} · {nuisance.ADAPTIVE}"
    rows = summary.set_index("方案")
    row = rows.loc[label]
    parts = []
    for name, metric, digits in (
        ("三日 CAR 的 RMSE", "收益RMSE", 3),
        ("组别概率的 Brier", "Brier", 4),
    ):
        paired = int(row[metric + "配对次数"])
        if paired:
            wins = int(row[metric + "改善次数"])
            parts.append(
                f"<div>{name}<strong>{rows.at[study.BASE, metric]:.{digits}f} → "
                f"{row[metric]:.{digits}f}</strong><small>{wins}/{paired} 次误差更小</small></div>"
            )
    if not parts:
        return "<p>没有可配对的分别选模结果，请在控制项逐次表查看原因。</p>"
    point = first.set_index("方案").loc[label]
    if pd.notna(point["估计值"]):
        parts.append(
            f"<div>主种子的阶段差<strong>{point['估计值']:+.3f} 个百分点</strong>"
            f"<small>95% 区间 [{point['下限']:+.3f}, {point['上限']:+.3f}]</small></div>"
        )
    return (
        "<b>原控制与全部扩展并分别选模的配对比较</b>"
        '<div class="scorecards">' + "".join(parts) + "</div>"
        "<small>箭头从原控制固定模型指向扩展选模方案，显示各轮误差中位数。"
        "误差越低越好。阶段差和区间取扩展选模方案的主种子。</small>"
    )


def overview(tables, seed):
    runs = tables[study.RUNS]
    summary = tables[study.SUMMARY]
    sample = runs.iloc[0]
    first = runs.loc[runs["种子"].eq(seed) & runs["方案"].ne(study.MEAN)]
    scores = summary[["方案", "特征数", *study.METRICS[:-1], "估计次数", "区间含零次数"]].copy()
    scores["特征数"] = scores["特征数"].map(lambda n: str(int(n)) if pd.notna(n) else "随折变化")
    scores.rename(
        columns={"收益R2": "收益 R²", "组别AUC": "组别 AUC", "收益RMSE": "收益 RMSE"}, inplace=True
    )
    principal = first[["方案", "估计值", "下限", "上限", "p值", "限制"]]
    supplement = (
        "另含市值、流通股占比、市净率、盈利市值比、换手率、研发费用率和经营现金流资产比。"
        if "加研发与现金流" in set(summary["方案"])
        else "本次未使用额外行情和财报快照。"
    )
    return "".join(
        [
            '<section id="overview" class="controls"><h2>同一批公司，两个预测任务</h2>',
            f"<p>共同样本 {sample['样本量']} 家，来自 {sample['行业数']} 个行业。"
            f"研发组 {sample['研发组']} 家，验证交付组 {sample['验证交付组']} 家。"
            f"共计划 {runs['种子'].nunique()} 次行业分折。每一折将整个行业留给验证，训练时看不到该行业的结果。</p>",
            _comparison(summary, first),
            "<p>加两项财务指营收资产比、归母利润营收比。加三项交易指市场 Beta、近五日收益、相对成交量。"
            "加五项将两组一起加入。全部扩展再加入词频对数和收益与波动的交互项。"
            + supplement
            + "</p>",
            "<p>分别选模固定变量，允许收益和组别各自挑选学习器。按任务选变量组固定正则化强度，"
            "在每个训练折内分别挑选控制项组合。这项探索在初步比较后增加，未用独立事件验证。</p>",
            _table(scores),
            "<small>表中预测指标为各次中位数。训练折均值分别使用训练公司的三日 CAR 均值和验证交付比例。"
            "RMSE 衡量收益误差，Brier 衡量概率误差，均越低越好。R²、AUC 越高越好。"
            "各次分折重复使用同一次公告，不能据此推断未来涨跌。</small>",
            f"<h2>主种子 {seed} 的阶段差，单位为百分点</h2>",
            _table(principal),
            "<small>验证交付组减研发组。每一行的 95% 区间均按行业聚类，不能用作跨次中位数的区间。"
            "未按 p 值或留出成绩更换主模型。L1 筛选和分别选模均在外层训练集内调参。"
            "平衡诊断比较原控制项，仅用重叠权重检查组间差异。</small></section>",
        ]
    )


def _errors(rows):
    fig = sheet(
        "controls",
        "增加特征或分别选模，预测误差有多大变化？",
        "圆点为分折中位数，横线覆盖第 25 至 75 百分位。虚线是原控制方案。两项误差均越低越好。",
        "同一批公司、相同行业划分。横线表示分折波动，不能当作置信区间。选模期间不使用外层验证结果。",
    )
    bottom, height = 0.178, 0.48
    step = height / len(rows)
    for i, name in enumerate(rows["方案"]):
        y = bottom + height - (i + 0.5) * step
        if name == study.BASE:
            fig.add_artist(
                Rectangle(
                    (0.058, y - step / 2),
                    0.89,
                    step,
                    color=MINT,
                    transform=fig.transFigure,
                    zorder=-1,
                )
            )
        fig.text(
            0.065,
            y,
            name,
            color=_color(name),
            va="center",
            size=10.6,
            weight="bold" if name == study.BASE else "normal",
        )
    fig.text(0.065, 0.687, "方案", color=SLATE, size=10.5)
    for metric, title, left, digits in [
        ("收益RMSE", "收益 RMSE（百分点）", 0.298, 3),
        ("Brier", "组别 Brier", 0.643, 4),
    ]:
        fig.text(left, 0.687, title, weight="bold", size=11.2)
        fig.text(left + 0.292, 0.687, "中位数", color=SLATE, ha="right", size=10.5)
        ax = axes(fig, [left, bottom, 0.223, height], "x")
        ax.set_facecolor("none")
        ax.set(yticks=[], ylim=(len(rows) - 0.5, -0.5))
        ax.margins(x=0.1)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        reference = rows.loc[rows["方案"].eq(study.BASE), metric].iloc[0]
        if pd.notna(reference):
            ax.axvline(reference, color=TEAL, ls="--", lw=1)
        for i, (_, row) in enumerate(rows.iterrows()):
            color = _color(row["方案"])
            value = row[metric]
            if pd.notna(value):
                lo, hi = row[metric + "下四分位"], row[metric + "上四分位"]
                ax.plot([lo, hi], [i, i], color=color, alpha=0.55, lw=4, solid_capstyle="round")
                ax.scatter(value, i, c=color, s=55, edgecolors="white", zorder=3)
            fig.text(
                left + 0.292,
                bottom + height - (i + 0.5) * step,
                f"{value:.{digits}f}" if pd.notna(value) else "—",
                color=color,
                va="center",
                ha="right",
                size=10.5,
            )
    return fig


def _selections(rows):
    fig = sheet(
        "controls",
        "收益和组别分别选中了哪些模型？",
        "每一外折都在训练行业内部重新比较候选模型。按公司累计预测平方误差，分别确定两项任务的模型。",
        "次数仅描述不同分折下的选择。一个模型入选更多次，不能证明其解释了业务阶段差异。",
    )
    methods = [("L1", BLUE), ("L2", TEAL), (dml.FOREST, RUST)]
    groups = list(rows.groupby(["控制项", "任务"], sort=False))
    ax = axes(fig, [0.286, 0.248, 0.646, 0.394], "x")
    ax.set(xlim=(0, 1), ylim=(len(groups) - 0.5, -0.5), yticks=[])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    for i, ((spec, task), frame) in enumerate(groups):
        fig.text(
            0.065,
            0.642 - (i + 0.5) * 0.394 / len(groups),
            f"{spec}   /   {task}    ·    {len(frame)} 次",
            va="center",
            size=11.4,
        )
        left = 0
        for family, color in methods:
            count = int(frame["学习器"].eq(family).sum())
            width = count / len(frame)
            ax.barh(i, width, left=left, color=color, height=0.53, label=family if i == 0 else None)
            if width >= 0.055:
                ax.text(
                    left + width / 2,
                    i,
                    str(count),
                    color="white",
                    va="center",
                    ha="center",
                    weight="bold",
                )
            left += width
    ax.legend(loc="lower right", bbox_to_anchor=(1.01, 1.02), ncol=3, frameon=False)
    fig.text(
        0.066, 0.14, "色块内数字为入选次数。小色块可展开内层选模表核对。", size=10.4, color=SLATE
    )
    return fig


def _blocks(rows, candidates):
    fig = sheet(
        "controls",
        "两项预测各自选了哪些控制变量？",
        "每个外折内分别比较各组变量，保持原正则化强度。条长与数字表示该组合在所有有效外折中的入选比例。",
        "探索性追加。所有组合都保留原控制项。入选比例反映分折敏感性，不能解释为变量的因果贡献。",
    )
    top, height = 0.655, 0.46
    fig.text(0.065, 0.69, "候选组合", size=10.5, color=SLATE)
    for i, label in enumerate(candidates):
        y = top - height * (i + 0.5) / len(candidates)
        fig.text(0.065, y, label, va="center", size=11.2, color=NAVY)
    for task, left, color in [("收益", 0.305, TEAL), ("组别", 0.645, BLUE)]:
        selected = rows.loc[rows["任务"].eq(task), "控制项"]
        shares = selected.value_counts(normalize=True).reindex(candidates, fill_value=0)
        fig.text(
            left, 0.69, f"{task}预测   ·   {len(selected)} 折", size=11, weight="bold", color=color
        )
        ax = axes(fig, [left, top - height, 0.236, height], "x")
        ax.set(yticks=[], xlim=(0, 1), ylim=(len(candidates) - 0.5, -0.5))
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
        ax.barh(range(len(candidates)), shares, color=color, height=0.48)
        for i, value in enumerate(shares):
            y = top - height * (i + 0.5) / len(candidates)
            fig.text(
                left + 0.29, y, f"{value:.1%}", va="center", ha="right", color=color, size=10.6
            )
    return fig


def control_charts(tables, seed):
    yield "预测误差对照", _errors(tables[study.SUMMARY])
    runs = tables[study.RUNS]
    point = runs.loc[runs["种子"].eq(seed) & runs["估计值"].notna()]
    if not point.empty:
        labels = list(point["方案"])
        yield (
            "业务阶段与区间",
            interval_chart(
                point,
                "controls",
                "验证交付组与研发组的三日超额收益差",
                f"主种子 {seed}，整行业留出并按行业聚类。虚线表示组间差为零，正值表示验证交付组收益较高。",
                labels,
                [_color(label) for label in labels],
                "仅展示主种子能估计的方案。各行均为逐项 95% 置信区间，分折变化与估计限制见表。",
            ),
        )
    choices = tables[study.CHOICES]
    if not choices.empty:
        adaptive = choices.loc[choices["方法"].eq(nuisance.ADAPTIVE)]
        if not adaptive.empty:
            yield "两项任务的模型选择", _selections(adaptive)
        blocks = choices.loc[choices["方法"].eq(nuisance.BLOCKS)]
        if not blocks.empty:
            candidates = [
                s
                for s in tables[study.SUMMARY]["方案"]
                if s not in (study.MEAN, nuisance.BLOCKS) and "·" not in s
            ]
            yield "两项任务的变量选择", _blocks(blocks, candidates)
