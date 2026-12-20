"""Coordinate private inputs and reproducible outputs. No estimator reads disk."""

import platform
import subprocess
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from market.assisted_labels import VERSION, read_assisted, verify_release
from market.assisted_study import estimate
from market.audit import AuditedData, audit
from market.charts import render, study_charts
from market.contract import RELEVANCE_FILE, aligned_features
from market.demo import simulate
from market.dml import Settings
from market.experiments import run
from market.forest_charts import forest_charts
from market.forest_trial import comparison_populations, populations, repeat, summarize
from market.heterogeneity import FOREST_TREES, INNER_FOLDS, LEAF_SIZE, SUBSAMPLE
from market.report import report
from market.snapshot import prepare_snapshot, save_json


def fingerprint(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def git_revision() -> str:
    """A program archive may lack Git. Do not attribute it to a parent checkout."""
    root = Path(__file__).resolve().parents[1]
    if (root / ".git").exists():
        try:
            return subprocess.check_output(
                ["git", "rev-parse", "--verify", "HEAD"],
                cwd=root,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return "未取得 Git 提交"


def provenance(mode: str, settings: Settings, explore: bool) -> dict:
    packages = ["numpy", "pandas", "scipy", "statsmodels", "scikit-learn", "matplotlib"]
    if explore:
        packages.append("econml")
    return {
        "模式": mode,
        "配置": asdict(settings),
        "因果森林": explore,
        "Python": platform.python_version(),
        "依赖": {name: version(name) for name in packages},
    }


def input_hashes(snapshot: Path, delivery: Path, labels: Path | None) -> dict:
    """Use role-relative names so identically named rosters remain distinguishable."""
    files = {
        "联调": (delivery, ["公司清单.csv", "文本特征_联调.csv", "BGE入选段落.csv"]),
        "复算": (snapshot / "复算输出", ["01_公司覆盖.csv", "05_事前变量.csv", "06_市场反应.csv"]),
    }
    if labels is not None:
        names = ["文本特征.csv", "阶段标签.csv"]
        names.extend(n for n in ["公司清单.csv", RELEVANCE_FILE] if (labels / n).is_file())
        files["冻结"] = labels, names
    return {
        f"{role}/{name}": fingerprint(folder / name)
        for role, (folder, names) in files.items()
        for name in names
    }


def save_audit(folder: Path, checked: AuditedData) -> list[Path]:
    """Stock identifiers stay in the private audit directory, outside the report."""
    files = []
    for name, records in [("排除清单", checked.exclusions), ("ROE校订", checked.corrections)]:
        path = folder / f"{name}.csv"
        records.to_csv(path, encoding="utf-8-sig", index=False)
        files.append(path)
    return files


def trial(samples, settings, repeats, metadata):
    """Use identical controls and comparison logic in the two auxiliary releases."""
    scores, strata = repeat(samples, settings, repeats)
    metadata["辅助分析"].update(
        {
            "重复次数": repeats,
            "外层折数": {s.name: s.outer_folds for s in samples},
            "内层折数": INNER_FOLDS,
            "每棵树抽样比例": SUBSAMPLE,
            "每折树数": FOREST_TREES,
            "叶节点最小样本": LEAF_SIZE,
            "例外": "仅广义阶段及剔除战略投资的探索性试算放宽总数 200 的限制",
        }
    )
    return summarize(samples, scores, strata)


def diagnostic_tables(companies, settings, repeats, metadata):
    from market import diagnostics

    metadata["Git提交"] = git_revision()
    runs = diagnostics.repeat(companies, settings, repeats)
    limited = runs.loc[runs["限制"].ne(""), ["种子", "模型", "设定", "限制"]]
    metadata["辅助分析"].update(
        {
            "分组": "广义阶段 1 对照阶段 2、3，固定三日 CAR 和完整控制项共同样本",
            "主种子": settings.seed,
            "末种子": settings.seed + repeats - 1,
            "重复次数": repeats,
            "分折": "按代码排序，按阶段二元组别分层，同一种子的全部设定共用分折",
            "实际折数": sorted(runs["折数"].unique().tolist()),
            "失败与限制": limited.to_dict("records"),
        }
    )
    return {diagnostics.RUNS: runs, diagnostics.SUMMARY: diagnostics.summarize(runs)}


def risk_tables(study, joined, cohort, snapshot, settings, repeats, metadata):
    from corpus import ROOT
    from market import controls, nuisance, risk_models as risk, risk_study, theme_risk

    folder = snapshot.parent / "history"
    x = study.designs[controls.FULL]
    holdings = ROOT / "holdings.csv"
    holding_hash = fingerprint(holdings)
    before = risk.digest(folder, joined.index)
    weights = theme_risk.read_weights(holdings, joined["来源主题"])
    panel = risk.load_panel(folder, snapshot, joined.index, x.index)
    # Exclude even the stage companies removed by the complete-case filters.
    peer = risk.industry_car(joined, cohort).loc[x.index]
    tables = risk_study.run(study, panel, peer, weights, settings, repeats)
    if risk.digest(folder, joined.index) != before or holding_hash != fingerprint(holdings):
        raise ValueError("计算期间长期行情或持仓发生变化，请核对快照")
    metadata["长期风险"] = {
        "行情SHA256": before,
        "持仓SHA256": holding_hash,
        "持仓主题": list(weights),
        "剔除自身后最低权重覆盖率": theme_risk.MIN_WEIGHT_SHARE,
        "估计窗口与最低天数": risk.MIN_DAYS,
        "长期风险特征": risk.LOADINGS,
        "沪深300三日涨跌幅之和": panel.event_market,
        "中证机器人三日相对沪深300": panel.event_spread,
        "事前日收益核对最大绝对差": panel.overlap_max,
        "事前日收益核对绝对差中位数": panel.overlap_median,
        "同行基准": f"排除广义阶段全体后，每个行业至少 {risk.MIN_PEERS} 家可用公司",
        "预测限定": "Huber 和四模型等权只考察收益预测，不用于 DML 推断",
        "Huber惩罚": nuisance.HUBER_GRID,
    }
    return tables


def control_tables(joined, args, snapshot, settings, metadata):
    from market import control_features, controls, nuisance
    from market.assisted_study import select_stages
    from market.samples import PRIMARY

    sample = select_stages(joined, PRIMARY)
    inputs = (snapshot, sample.index, args.supplement)
    before = control_features.source_digest(*inputs)
    extra, reasons = control_features.build(*inputs)
    study = controls.prepare(sample, extra)
    if args.command == "risk":
        from market import risk_study

        tables = risk_tables(
            study, joined, sample.index, snapshot, settings, args.repeats, metadata
        )
        runs = tables[risk_study.RUNS]
        grids = {key: {"L1": grid["L1"]} for key, grid in nuisance.GRID.items()}
        designs = {controls.FULL: study.designs[controls.FULL]}
    else:
        tables = controls.run(study, settings, args.repeats)
        runs = tables[controls.RUNS]
        grids = nuisance.GRID
        designs = study.designs
        metadata["辅助分析"]["按任务选变量组"] = (
            "探索性追加。固定原正则化参数，两项任务在内层独立选择控制项组合。"
        )
    if control_features.source_digest(*inputs) != before:
        raise ValueError("运行中控制项原始输入变动，请核对快照")
    metadata["Git提交"] = git_revision()
    metadata["辅助分析"].update(
        {
            "分组": "固定广义阶段共同样本，验证交付组减研发组，三日 CAR",
            "重复次数": args.repeats,
            "主种子": settings.seed,
            "末种子": settings.seed + args.repeats - 1,
            "分折": "外层和内层均整行业留出，按公司汇总折外误差，按行业聚类推断",
            "内层折数": nuisance.INNER,
            "候选参数": grids,
            "控制项原始输入SHA256": before,
            "额外快照": args.supplement is not None,
            "各方案控制项": {name: list(frame) for name, frame in designs.items()},
            "入选前": len(sample),
            "补充项排除原因": reasons,
            **study.sizes,
            "估计受限行数": int(runs["限制"].ne("").sum()),
        }
    )
    return tables


def assisted_tables(args, checked, snapshot, settings, metadata):
    """Read the pinned release once, and fail closed if inputs change during estimation."""
    if metadata["因果森林"] and args.repeats < 1:
        raise ValueError("森林重复次数必须为正")
    features = read_assisted(args.labels, args.seal, args.delivery, snapshot, checked.features)
    joined = checked.companies.join(features, validate="one_to_one")
    metadata["辅助分析"] = {
        "交付": VERSION,
        "双人独立人工冻结": False,
        "清单SHA256": args.seal.lower(),
        "分组": "广义、人形按各自项目阶段比较。仅筛人形相关性时保留广义阶段。",
    }
    metadata["标注状态"] = features["标注状态"].value_counts().to_dict()
    if args.command == "diagnostics":
        tables = diagnostic_tables(joined, settings, args.repeats, metadata)
    elif args.command in ("controls", "risk"):
        tables = control_tables(joined, args, snapshot, settings, metadata)
    elif args.command == "benchmark":
        from market.benchmarks import PEER_MINIMA, benchmark_tables

        metadata["辅助分析"]["分组"] = "广义阶段 2、3 减阶段 1。样本均值纳入主表全部三日可用公司。"
        metadata["基准对照"] = {
            "日期": "2026-11-16 收盘至 2026-11-19 收盘",
            "同行最少家数": PEER_MINIMA,
            "同行范围": "主表三日可用公司，同一行业，剔除自身",
            "指数行情SHA256": fingerprint(snapshot / "行情" / "000300.csv"),
        }
        tables = benchmark_tables(joined, checked.panel.daily, checked.panel.market_daily, settings)
    else:
        tables = estimate(joined, checked.panel.daily, settings)
    if metadata["因果森林"]:
        samples = comparison_populations(joined)
        tables.update(trial(samples, settings, args.repeats, metadata))
    verify_release(args.labels, args.seal)
    return tables


def execute(args) -> Path:
    mode = "audit" if args.command == "prepare" else args.command
    workspace = args.workspace.resolve()
    folder = workspace / mode
    settings = Settings(seed=getattr(args, "seed", 20261117))
    explore = mode == "forest" or (mode in ("formal", "demo", "assisted") and not args.skip_forest)
    metadata = provenance(mode, settings, explore)
    counts, tables, audit_files = None, {}, []

    if mode == "demo":
        companies, daily = simulate(settings.seed)
        metadata["模拟公司"] = len(companies)
    else:
        snapshot = workspace / "snapshot"
        if args.command == "prepare":
            prepare_snapshot(args.source, workspace, args.extra, args.fetch_missing)
        checked = audit(snapshot, args.delivery, args.compare_v1)
        counts = checked.counts
        print("核验通过", counts)
        metadata.update({"样本": "v2", "覆盖": counts})
        labels = args.labels if mode == "formal" else None
        metadata["输入SHA256"] = input_hashes(snapshot, args.delivery, labels)
        if mode == "audit":
            folder.mkdir(parents=True, exist_ok=True)
            audit_files = save_audit(folder, checked)
        elif mode in ("assisted", "benchmark", "diagnostics", "controls", "risk"):
            tables = assisted_tables(args, checked, snapshot, settings, metadata)
            if metadata["输入SHA256"] != input_hashes(snapshot, args.delivery, labels):
                raise ValueError("计算期间联调或市场表发生变化")
        elif mode == "forest":
            samples = populations(checked, args.auxiliary)
            metadata["辅助分析"] = {
                "交付": "v03，未冻结",
                "辅助表SHA256": fingerprint(args.auxiliary),
            }
            tables = trial(samples, settings, args.repeats, metadata)
        else:
            features = checked.features
            if labels is not None:
                features = aligned_features(labels, features, snapshot)
                frozen = features.loc[features["标注状态"].eq("已冻结"), "业务阶段"]
                metadata["冻结阶段"] = frozen.value_counts().to_dict()
            companies = checked.companies.join(features, validate="one_to_one")
            daily = checked.panel.daily
            metadata["标注状态"] = features["标注状态"].value_counts().to_dict()

    if mode in ("demo", "formal", "preview"):
        results = run(companies, daily, settings, grouped=mode != "preview", explore=explore)
        tables = results.tables()
    if tables:
        metadata["输出行数"] = {name: len(table) for name, table in tables.items()}
        print("汇总记录", metadata["输出行数"])
    folder.mkdir(parents=True, exist_ok=True)
    if args.tables_only:
        figures = ()
    elif mode == "forest":
        figures = forest_charts(tables)
    elif mode == "assisted":
        from market.assisted_charts import assisted_charts

        figures = assisted_charts(tables, counts)
    elif mode == "benchmark":
        from market.benchmark_charts import benchmark_charts

        figures = benchmark_charts(tables)
    elif mode == "diagnostics":
        from market.diagnostic_charts import diagnostic_charts

        figures = diagnostic_charts(tables)
    elif mode == "risk":
        from market.risk_charts import risk_charts

        figures = risk_charts(tables, settings.seed)
    elif mode == "controls":
        from market.control_charts import control_charts

        figures = control_charts(tables, settings.seed)
    else:
        figures = study_charts(mode, tables, counts)
    images = [] if args.tables_only else render(folder / "图表", figures)
    output, files = report(folder, mode, images, tables, settings.seed, counts)
    metadata["本次产物SHA256"] = {
        p.relative_to(folder).as_posix(): fingerprint(p) for p in [*audit_files, *files]
    }
    save_json(folder / "运行记录.json", metadata)
    print("已保存", output)
    return output
