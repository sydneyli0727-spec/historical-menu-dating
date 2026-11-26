"""Rebuild Member A's figures from frozen EDA data and Round 3 CSVs.

No estimator is fitted, loaded, tuned, or used to generate new predictions.
Run: python visualization/build_eda_and_model_figures.py
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import platform
import re
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

PERIODS = ["pre1900", "1900s", "1910s", "1920_1939", "1940_1959", "1960plus"]
LABELS = ["Before 1900", "1900–1909", "1910–1919", "1920–1939", "1940–1959", "1960 and After"]
LABEL = dict(zip(PERIODS, LABELS))
COLORS = ["#79619B", "#3477A5", "#289D97", "#BD9139", "#C36A52", "#975A7F"]
COLOR = dict(zip(PERIODS, COLORS))
MODELS = {
    "B0": "Majority Classifier",
    "M1": "Word TF-IDF + Linear SVM",
    "M2": "Word TF-IDF + Logistic Regression",
    "M3": "Character TF-IDF + Linear SVM",
}
INK, MUTED, GRID = "#192E40", "#596A78", "#E1E7EB"
MODEL_COLOR = {"B0": "#A8B1B9", "M1": "#246D96", "M2": "#C2842D", "M3": "#8B5B8C"}


def split_names(text):
    # The supplied processed text contains literal backslash-n separators.
    return [s.strip() for s in str(text).replace("\\n", "\n").splitlines() if s.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path(__file__).resolve().parent
    parser.add_argument("--source-root", type=Path, default=base / "inputs")
    parser.add_argument("--output-root", type=Path, default=base.parent / "generated" / "visualization")
    parser.add_argument("--dpi", type=int, default=220)
    args = parser.parse_args()
    source, out = args.source_root.resolve(), args.output_root.resolve()
    for folder in ["EDA_Figures", "Model_Figures", "Model_Figures/Cases", "Derived_Data"]:
        (out / folder).mkdir(parents=True, exist_ok=True)
    eda, r3 = source / "eda", source / "round3"
    read = lambda p: pd.read_csv(p, encoding="utf-8-sig")
    menus = read(base.parent / "model/data/processed/menus_model.csv.gz")
    decades = read(eda / "decade_counts.csv")
    years = read(eda / "year_counts.csv")
    classes = read(eda / "provisional_period_counts.csv").set_index("provisional_period").loc[PERIODS]
    lengths = read(eda / "menu_length_by_period.csv").set_index("provisional_period").loc[PERIODS]
    metrics = read(base.parent / "model/experiments/round3/runs/main/handoff/model_comparison_test.csv").set_index("model_id").loc[list(MODELS)]
    perclass = read(base.parent / "model/experiments/round3/runs/main/handoff/per_class_metrics.csv")
    confusions = read(base.parent / "model/experiments/round3/runs/main/handoff/confusion_matrices_long.csv")
    locations = read(base.parent / "model/experiments/round3/runs/main/handoff/location_proxy_comparison.csv")
    features = read(base.parent / "model/experiments/round3/runs/main/handoff/top_features.csv")
    cases = read(r3 / "cases/selected_cases.csv").set_index("case_id")
    saved_predictions = read(r3 / "cases/case_predictions_long.csv")
    quality = json.loads((eda / "quality_summary.json").read_text(encoding="utf-8-sig"))
    N, TEST_N = len(menus), int(metrics.loc["M1", "n"])
    dish_sets = menus.text.map(lambda s: set(split_names(s)))
    counts = Counter(name for names in dish_sets for name in names)
    # Alphabetical ties make the ranking deterministic across Python hash seeds.
    freq = pd.DataFrame(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])), columns=["normalized_dish_name", "menu_count"])
    freq["prevalence"] = freq.menu_count / N
    keywords = freq[freq.normalized_dish_name.str.fullmatch(r"[a-z]+")].head(8).normalized_dish_name.tolist()
    token_sets = menus.text.map(lambda t: set(re.findall(r"(?u)\b\w+\b", "\n".join(split_names(t)))))
    trend_rows = []
    for word in keywords:
        contains = token_sets.map(lambda s: word in s)
        for period in PERIODS:
            mask = menus.provisional_period.eq(period)
            k, n = int((contains & mask).sum()), int(mask.sum())
            trend_rows.append(dict(keyword=word, period=period, menus_with_keyword=k, period_menus=n, prevalence=k/n))
    trends = pd.DataFrame(trend_rows)
    length_rows = []
    for period in PERIODS:
        a = menus.loc[menus.provisional_period.eq(period), "n_unique_dishes"]
        q1, med, q3 = a.quantile([.25, .5, .75])
        iqr = q3-q1
        length_rows.append(dict(period=period, n=len(a), minimum=int(a.min()), q1=q1, median=med,
                                q3=q3, mean=a.mean(), maximum=int(a.max()),
                                outliers_1_5_iqr=int(((a < q1-1.5*iqr)|(a > q3+1.5*iqr)).sum())))
    length_table = pd.DataFrame(length_rows).set_index("period")

    # Evidence checks reconcile the supplied summaries and saved results.
    checks = []
    def check(name, condition):
        condition = bool(condition)
        checks.append({"check": name, "passed": condition})
        if not condition:
            raise ValueError("Evidence reconciliation failed: " + name)
    check("one row per menu_id", menus.menu_id.is_unique)
    check("all processed menus eligible", menus.eligible.all())
    check("EDA total equals quality summary", N == quality["eligible_menus"])
    check("dish separators and unique-name lengths", (dish_sets.map(len) == menus.n_unique_dishes).all())
    check("period counts", menus.provisional_period.value_counts().reindex(PERIODS).equals(classes.menus.astype("int64")))
    check("decade counts", np.array_equal(menus.groupby("decade").size().reindex(decades.decade).values, decades.eligible_menus.values))
    check("year counts", np.array_equal(menus.groupby("year").size().reindex(years.year, fill_value=0).values, years.eligible_menus.values))
    check("historical year range", (int(menus.year.min()), int(menus.year.max())) == (quality["eligible_year_min"], quality["eligible_year_max"]))
    for col, calc in [("median", "median"), ("mean", "mean"), ("min", "minimum"), ("max", "maximum")]:
        check("saved menu-length " + col, np.allclose(lengths[col], length_table[calc], rtol=1e-12))
    for model in MODELS:
        cm = confusions[confusions.model_id.eq(model)].pivot(index="true_period", columns="predicted_period", values="count").loc[PERIODS, PERIODS]
        pc = perclass[perclass.model_id.eq(model)].set_index("period").loc[PERIODS]
        check(model + " confusion total", int(cm.values.sum()) == TEST_N)
        check(model + " row supports", np.array_equal(cm.sum(axis=1).values, pc.support.values))
        check(model + " saved accuracy", np.isclose(np.trace(cm)/TEST_N, metrics.loc[model, "accuracy"], atol=1e-12))
        check(model + " saved macro-F1", np.isclose(pc.f1.mean(), metrics.loc[model, "macro_f1"], atol=1e-12))
        check(model + " saved class F1", np.allclose(2*np.diag(cm)/(cm.sum(axis=1).values+cm.sum(axis=0).values), pc.f1.values))
        check(model + " location subsets exhaust test", int(locations.loc[locations.model_id.eq(model), "n"].sum()) == TEST_N)
    for case_id, case in cases.iterrows():
        row = menus.set_index("menu_id").loc[case.menu_id]
        check(case_id + " year and period", case.true_year == row.year and case.true_period == row.provisional_period)
        check(case_id + " model text", split_names(case.dish_text) == split_names(row.text))
        txt = (r3 / f"cases/{case_id}_menu_{case.menu_id}_model_text.txt").read_text(encoding="utf-8-sig").rstrip("\n")
        check(case_id + " full text file", split_names(txt) == split_names(row.text))
        for model in MODELS:
            saved = saved_predictions[(saved_predictions.case_id == case_id) & (saved_predictions.model_id == model)].iloc[0]
            check(case_id + " " + model + " saved prediction", saved.predicted_period == case[model + "_predicted_period"])
    check("six distinct case duplicate groups", cases.duplicate_group.nunique() == 6)
    freq.to_csv(out / "Derived_Data/dish_menu_frequency.csv.gz", index=False, compression="gzip")
    freq.head(20).to_csv(out / "Derived_Data/top20_dishes.csv", index=False)
    trends.to_csv(out / "Derived_Data/vocabulary_prevalence.csv", index=False)
    length_table.to_csv(out / "Derived_Data/menu_length_plot_statistics.csv")
    class_export = classes.copy()
    class_export["share"] = classes.menus/N
    class_export.to_csv(out / "Derived_Data/class_counts_and_shares.csv")
    check("all vocabulary rates bounded", trends.prevalence.between(0, 1).all())
    check("dish document counts bounded", freq.menu_count.between(1, N).all())

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.titlesize": 16,
                         "axes.labelsize": 13, "axes.edgecolor": GRID, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                         "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False})
    records = []
    def canvas(title, subtitle, size=(16, 9)):
        fig = plt.figure(figsize=size)
        heading = fig.text(.055, .947, title, fontsize=25, weight="bold", va="top")
        fig.canvas.draw()
        heading_width = heading.get_window_extent(fig.canvas.get_renderer()).width
        if heading_width > fig.bbox.width*.89:
            heading.set_fontsize(25 * fig.bbox.width*.89 / heading_width)
        fig.text(.055, .893, subtitle, fontsize=13, color=MUTED, va="top")
        return fig

    def footer(fig, text):
        fig.text(.055, .037, text, fontsize=10, color=MUTED, va="bottom", linespacing=1.5)

    def save(fig, stem, title, source_files, finding, limit, zh, recommended):
        folder = "EDA_Figures" if stem.startswith("EDA") else "Model_Figures"
        rel = f"{folder}/{stem}"
        fig.savefig(out / f"{rel}.png", dpi=args.dpi)
        fig.savefig(out / f"{rel}.svg")
        plt.close(fig)
        records.append(dict(stem=stem, title=title, path=rel, sources=[("model/experiments/round3/runs/main/handoff/"+p[12:] if p.startswith("round3/data/") else "model/data/"+p if p.startswith("processed/") else "generated/visualization/"+p if p.startswith("Derived_Data/") else "visualization/inputs/"+p) for p in source_files],
                            finding=finding, limit=limit, zh=zh, recommended=recommended))
        print("Saved", stem, flush=True)

    def grid(ax, axis="y"):
        ax.set_axisbelow(True)
        ax.grid(axis=axis, color=GRID, linewidth=.8)

    # EDA 1: reuse the supplied eligible-menu count, not valid-date-only counts.
    stem, title = "EDA_01_Menus_by_Decade", "Historical Menu Distribution by Decade"
    fig = canvas(title, f"{N:,} eligible menus · {int(menus.year.min())}–{int(menus.year.max())} · one observation per menu")
    ax = fig.add_axes([.08, .19, .87, .62])
    def decade_color(d):
        return COLOR["pre1900" if d < 1900 else "1900s" if d < 1910 else "1910s" if d < 1920 else "1920_1939" if d < 1940 else "1940_1959" if d < 1960 else "1960plus"]
    bars = ax.bar(np.arange(len(decades)), decades.eligible_menus, color=[decade_color(d) for d in decades.decade], width=.7)
    ax.bar_label(bars, labels=[f"{n:,}" for n in decades.eligible_menus], padding=5, fontsize=10)
    ax.set_xticks(np.arange(len(decades)), [f"{d}s" for d in decades.decade], rotation=45, ha="right")
    ax.set_ylabel("Number of eligible menus")
    ax.set_xlabel("Decade")
    ax.set_ylim(0, 8200)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}")); grid(ax)
    share_early = classes.loc[["1900s", "1910s"], "menus"].sum()/N
    ax.text(.98, .87, f"1900–1919 accounts for {share_early:.1%}\nof all eligible menus", transform=ax.transAxes, ha="right", fontsize=17)
    footer(fig, "Source: visualization/inputs/eda/decade_counts.csv; year_counts.csv. Counts use eligible_menus.\nCollection coverage is uneven; these counts do not measure historical restaurant activity.")
    save(fig, stem, title, ["eda/decade_counts.csv", "eda/year_counts.csv", "eda/quality_summary.json"],
         f"The {N:,} eligible menus span 1851–2015. The 1900s contain 7,077 menus, and 1900–1919 accounts for {share_early:.1%} of the eligible collection.",
         "Collection and digitization patterns affect coverage. Sparse decades do not imply that few restaurants existed.",
         "横轴是十年，纵轴是有效菜单份数。1900年代最多，1900—1919年合计占62.3%；这说明馆藏样本集中，不能说那个时代餐厅最多。", "Core: data coverage")

    # EDA 2: unequal period widths are explicit.
    stem, title = "EDA_02_Class_Distribution", "Six-Period Class Distribution"
    fig = canvas(title, f"{N:,} eligible menus · counts and shares · period widths are unequal")
    ax = fig.add_axes([.20, .19, .70, .62])
    vals = classes.menus.values
    bars = ax.barh(np.arange(6), vals, color=COLORS, height=.62)
    ax.set_yticks(np.arange(6), LABELS); ax.invert_yaxis()
    ax.bar_label(bars, labels=[f"{v:,}  ({v/N:.1%})" for v in vals], padding=9, fontsize=14)
    ax.set_xlim(0, max(vals)*1.25); ax.set_xlabel("Number of eligible menus"); grid(ax, "x")
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    footer(fig, "Source: visualization/inputs/eda/provisional_period_counts.csv. Menu counts, not duplicate-group counts.\nThe largest class has 4.9 times as many menus as the smallest; periods are not equal-length time windows.")
    save(fig, stem, title, ["eda/provisional_period_counts.csv"],
         f"1900–1909 is the largest class ({vals[1]:,}; {vals[1]/N:.1%}), whereas 1960 and After is the smallest ({vals[-1]:,}; {vals[-1]/N:.1%}). Their sample-count ratio is {vals[1]/vals[-1]:.2f}:1.",
         "Counts refer to menus, including members of duplicate groups. The six periods have different widths, and imbalance motivates reporting Macro-F1 alongside accuracy.",
         "六类菜单数量不一样：1900—1909年占41.8%，1960年及以后占8.6%。因此不能只看总体猜对率，还要看每一类是否都能识别。", "Core: class imbalance")

    # EDA 3: real distributions; all extremes retained on a logarithmic axis.
    stem, title = "EDA_03_Menu_Length", "Menu Length Distribution by Historical Period"
    fig = canvas(title, "Distinct normalized dish names per menu · all menus retained · logarithmic vertical axis")
    ax = fig.add_axes([.08, .21, .88, .59])
    arrays = [menus.loc[menus.provisional_period.eq(p), "n_unique_dishes"].values for p in PERIODS]
    bp = ax.boxplot(arrays, patch_artist=True, widths=.55, whis=1.5,
                    medianprops={"color": INK, "linewidth": 2.2},
                    flierprops={"marker": ".", "markersize": 3, "alpha": .30, "markeredgecolor": MUTED})
    for patch, color in zip(bp["boxes"], COLORS): patch.set(facecolor=color, alpha=.65)
    ax.set_yscale("log"); ax.set_ylim(.8, 1800)
    ticks = [1, 5, 10, 25, 50, 100, 250, 500, 1000]
    ax.set_yticks(ticks, [str(t) for t in ticks]); grid(ax)
    ax.set_xticks(range(1, 7), [f"{LABEL[p]}\nn = {classes.loc[p, 'menus']:,}" for p in PERIODS], fontsize=11)
    ax.set_ylabel("Distinct dish names per menu (log scale)")
    for i, p in enumerate(PERIODS, 1):
        ax.text(i, 1150, f"Median {lengths.loc[p, 'median']:g}", ha="center", fontsize=12, weight="bold")
        ax.text(i+.29, lengths.loc[p, "max"], f"max {lengths.loc[p, 'max']:g}", fontsize=9, color=MUTED)
    footer(fig, "Source: processed/menus_model.csv.gz; saved eda/menu_length_by_period.csv (medians and ranges reconciled).\nBoxes: 25th–75th percentiles; line: median; whiskers: within 1.5×IQR; dots: observations beyond whiskers. No truncation.")
    save(fig, stem, title, ["processed/menus_model.csv.gz", "eda/menu_length_by_period.csv"],
         "Median menu lengths are 26, 30, 46, 32, 75 and 55 distinct dish names in chronological class order. The longest menu contains 905 names and belongs to 1920–1939.",
         "Length counts distinct normalized names, not all printed menu entries. The log axis preserves extreme menus; observed differences do not establish a historical cause.",
         "箱子展示每类菜单长度的分布，中间线是中位数。六类中位数为26、30、46、32、75、55道；最长905道，所以用对数坐标保留极端值，不把长菜单悄悄删掉。", "Supporting: menu structure")

    # EDA 4: complete normalized dish names, document frequency, no fuzzy merging.
    stem, title = "EDA_04_Most_Frequent_Dishes", "Most Frequent Dishes in the Eligible Menu Collection"
    fig = canvas(title, f"Top 20 complete normalized dish names · counted at most once per menu · N = {N:,}")
    ax = fig.add_axes([.23, .16, .67, .67])
    top = freq.head(20)
    bars = ax.barh(np.arange(20), top.menu_count, color="#3477A5", height=.72)
    ax.set_yticks(np.arange(20), top.normalized_dish_name, fontsize=11); ax.invert_yaxis()
    ax.bar_label(bars, labels=[f"{v:,} ({v/N:.1%})" for v in top.menu_count], padding=6, fontsize=10)
    ax.set_xlim(0, top.menu_count.max()*1.23); ax.set_xlabel("Distinct menu IDs containing the complete dish name")
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}")); grid(ax, "x")
    footer(fig, "Source: model/data/processed/menus_model.csv.gz. Exact normalized full-name matching; beverages are included.\nSynonyms, languages and variants remain separate. Counts describe this collection, not population food popularity.")
    save(fig, stem, title, ["processed/menus_model.csv.gz"],
         f"Coffee occurs as a complete normalized dish name in 7,900 menus ({7900/N:.1%}), followed by olives (4,512) and celery (4,413). Each name contributes at most one count per menu ID.",
         "This uses the eligible collection, not all raw records. It includes beverages, does not merge synonyms or translations, and does not collapse different menu IDs in a duplicate group.",
         "统计的是有多少份菜单写了完整菜名，而不是一道菜重复写了多少遍。coffee出现在7,900份菜单中；咖啡等饮品也算菜单条目。不同拼写和不同语言没有强行合并。", "Supporting: accessible data example")

    # EDA 5: choose eight keywords using observed standalone-dish frequency.
    stem, title = "EDA_05_Vocabulary_Trends", "Vocabulary Prevalence Across Historical Periods"
    fig = canvas(title, "Eight most frequent single-word dish names · whole-word occurrence anywhere in a menu · share of menus")
    gs = fig.add_gridspec(2, 4, left=.07, right=.96, bottom=.22, top=.82, hspace=.48, wspace=.20)
    short_labels = ["Before\n1900", "1900–\n1909", "1910–\n1919", "1920–\n1939", "1940–\n1959", "1960\nand After"]
    max_rate = np.ceil(trends.prevalence.max()*10)/10
    for i, word in enumerate(keywords):
        ax = fig.add_subplot(gs[i//4, i%4])
        t = trends[trends.keyword.eq(word)].set_index("period").loc[PERIODS]
        ax.plot(range(6), t.prevalence, color="#9AA8B2", linewidth=1.8)
        ax.scatter(range(6), t.prevalence, c=COLORS, s=48, zorder=3)
        ax.set_title(word, loc="left", weight="bold")
        ax.set_ylim(0, max_rate+.025); ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xticks(range(6), short_labels, fontsize=8)
        if i%4: ax.tick_params(axis="y", labelleft=False)
        grid(ax)
    fig.text(.07, .135, "Period denominators: " + "; ".join(f"{LABEL[p]} n={classes.loc[p, 'menus']:,}" for p in PERIODS[:3]), fontsize=10, color=MUTED)
    fig.text(.07, .109, "; ".join(f"{LABEL[p]} n={classes.loc[p, 'menus']:,}" for p in PERIODS[3:]), fontsize=10, color=MUTED)
    footer(fig, "Source: processed/menus_model.csv.gz. Rate = menus containing keyword / eligible menus in that period.\nEqual horizontal spacing indicates ordered categories, not equal time intervals. Occurrence is not model importance.")
    coffee = trends[trends.keyword.eq("coffee")].set_index("period")
    save(fig, stem, title, ["processed/menus_model.csv.gz", "Derived_Data/vocabulary_prevalence.csv"],
         f"The data-selected keywords are {', '.join(keywords)}. Coffee appears anywhere as a whole word in {coffee.loc['pre1900', 'prevalence']:.1%} of Before 1900 menus and {coffee.loc['1940_1959', 'prevalence']:.1%} of 1940–1959 menus; every rate uses its own period denominator.",
         "Selection takes the eight most frequent ASCII alphabetic single-word complete dish names, ranked by distinct-menu count, then measures exact whole-word occurrence in any dish. No stemming, translation or synonym merging is applied. This is full-collection descriptive EDA, not training-only feature selection or a causal trend.",
         "先从真实统计里选最常见的8个单词菜名，再看每个时期有多大比例的菜单含这个词。每份菜单对每个词最多计一次；这是词汇出现比例，不是模型给词打的权重。", "Optional: vocabulary discussion")

    # ML 1: unchanged saved metrics; no confidence intervals invented.
    stem, title = "ML_01_Model_Comparison", "Six-Period Classification on the Legacy Test Set"
    fig = canvas(title, "Round 3 saved results · final training n = 13,551 · legacy test n = 3,389")
    ax = fig.add_axes([.08, .27, .88, .52])
    x, width = np.arange(4), .32
    for offset, metric, label, color in [(-width/2, "accuracy", "Accuracy", "#3477A5"), (width/2, "macro_f1", "Macro-F1", "#C2842D")]:
        bars = ax.bar(x+offset, metrics[metric], width, label=label, color=color)
        ax.bar_label(bars, labels=[f"{v:.2%}" for v in metrics[metric]], padding=5, fontsize=13)
    ax.set_xticks(x, ["B0\nMajority\nClassifier", "M1\nWord TF-IDF +\nLinear SVM", "M2\nWord TF-IDF +\nLogistic Regression", "M3\nCharacter TF-IDF +\nLinear SVM"], fontsize=12)
    ax.set_ylim(0, 1); ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.set_ylabel("Score (%)"); grid(ax)
    ax.legend(loc="upper left", frameon=False, ncols=2)
    fig.text(.08, .145, "M1: highest observed Macro-F1.     M2: preselected during validation.", fontsize=15, weight="bold")
    footer(fig, "Source: model/experiments/round3/runs/main/handoff/model_comparison_test.csv. All scores are saved values shown as percentages.\nThe test set was inspected in Round 1: this is a legacy exploratory evaluation, not a fresh confirmatory test. No significance claim.")
    save(fig, stem, title, ["round3/data/model_comparison_test.csv", "round3/data/model_comparison_validation.csv", "round3/VISUALIZATION_GUIDE_EN.md"],
         f"M1 has the highest observed legacy-test Macro-F1 ({metrics.loc['M1','macro_f1']:.2%}) and accuracy ({metrics.loc['M1','accuracy']:.2%}). M2 was preselected during validation; M1, M2 and M3 have closely spaced Macro-F1 scores ({metrics.loc['M3','macro_f1']:.2%}–{metrics.loc['M1','macro_f1']:.2%}).",
         "This test set was already inspected in Round 1 and is labeled legacy_exploratory. M1's descriptive lead is not proof of statistical superiority, and the test ranking must not replace the validation selection.",
         "B0总猜最多的类别，准确率也有41.55%，但Macro-F1只有9.78%。三个学习模型的准确率约80%。M1在旧测试集略高，M2才是验证阶段预先选定的模型，不能看到测试分数后偷换选择。", "Core: principal results")

    # ML 2: numerical heatmap avoids overlapping grouped labels.
    stem, title = "ML_02_Per_Class_F1", "F1 by Historical Period"
    fig = canvas(title, "Round 3 saved class scores · M1, M2 and M3 · legacy test n = 3,389")
    ax = fig.add_axes([.13, .30, .77, .43])
    matrix = perclass[perclass.model_id.isin(["M1", "M2", "M3"])].pivot(index="model_id", columns="period", values="f1").loc[["M1", "M2", "M3"], PERIODS]
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    supports = perclass[perclass.model_id.eq("M1")].set_index("period").loc[PERIODS, "support"]
    ax.set_xticks(range(6), [f"{LABEL[p]}\nn = {supports[p]:,}" for p in PERIODS], fontsize=11)
    ax.set_yticks(range(3), ["M1", "M2", "M3"], fontsize=15)
    for i in range(3):
        for j in range(6): ax.text(j, i, f"{matrix.iloc[i,j]:.2%}", ha="center", va="center", fontsize=17, weight="bold", color="white" if matrix.iloc[i,j]>.6 else INK)
    cb = fig.colorbar(im, cax=fig.add_axes([.92, .30, .014, .43])); cb.ax.yaxis.set_major_formatter(PercentFormatter(1)); cb.set_label("F1 (%)")
    for tick, color in zip(ax.get_xticklabels(), COLORS): tick.set_color(color)
    fig.text(.13, .18, "M1: Before 1900 = 59.97% F1; 1910–1919 = 86.44% F1.", fontsize=16, weight="bold")
    footer(fig, "Source: model/experiments/round3/runs/main/handoff/per_class_metrics.csv. Support is the number of true test menus in each class.\nM1: Word TF-IDF + Linear SVM; M2: Word TF-IDF + Logistic Regression; M3: Character TF-IDF + Linear SVM.")
    save(fig, stem, title, ["round3/data/per_class_metrics.csv"],
         "For M1, Before 1900 has the lowest class F1 (59.97%), whereas 1910–1919 has the highest (86.44%). The shared pattern across the three learning systems shows that historical periods differ in classification difficulty.",
         "Test support and period widths differ across classes. F1 is the harmonic mean of precision and recall, not a class-specific accuracy or the proportion correctly classified.",
         "F1同时考虑某类有没有被漏掉、有没有把别类误认成它。M1对1900年前较弱，对1910—1919年较好；不能把F1直接说成该类猜对率。", "Supporting: class-level difficulty")

    # ML 3: raw counts plus row percentages; chronological class order.
    stem, title = "ML_03_Confusion_Matrix", "Confusion Counts — M1 Word TF-IDF + Linear SVM"
    fig = canvas(title, "Legacy test n = 3,389 · cell label = raw count and share of its actual-period row")
    cm = confusions[confusions.model_id.eq("M1")].pivot(index="true_period", columns="predicted_period", values="count").loc[PERIODS, PERIODS]
    rates = cm.div(cm.sum(axis=1), axis=0)
    ax = fig.add_axes([.16, .20, .56, .62])
    im = ax.imshow(rates, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(6), ["Before\n1900", "1900–1909", "1910–1919", "1920–1939", "1940–1959", "1960\nand After"], fontsize=10)
    ax.set_yticks(range(6), LABELS, fontsize=11)
    ax.set_xlabel("Predicted period", labelpad=12); ax.set_ylabel("Actual period", labelpad=12)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{cm.iloc[i,j]:,}\n{rates.iloc[i,j]:.1%}", ha="center", va="center", fontsize=12, color="white" if rates.iloc[i,j]>.5 else INK)
    for row, col in [(0,1),(1,0)]: ax.add_patch(Rectangle((col-.5,row-.5),1,1,fill=False,edgecolor="#C2842D",linewidth=3))
    cb = fig.colorbar(im, cax=fig.add_axes([.74, .20, .014, .62])); cb.ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.text(.80, .70, "ADJACENT ERRORS", fontsize=12, weight="bold", color="#976522")
    fig.text(.80, .62, "Before 1900\nto 1900–1909", fontsize=13)
    fig.text(.80, .53, f"120 / 362\n{120/362:.1%} of actual class", fontsize=15, weight="bold")
    fig.text(.80, .39, "1900–1909\nto Before 1900", fontsize=13)
    fig.text(.80, .30, f"156 / 1,408\n{156/1408:.1%} of actual class", fontsize=15, weight="bold")
    footer(fig, "Source: model/experiments/round3/runs/main/handoff/confusion_matrices_long.csv. Raw counts retained; color uses row-normalized percentages.\nRead rows as actual periods and columns as predicted periods. Six-class order is chronological.")
    save(fig, stem, title, ["round3/data/confusion_matrices_long.csv"],
         "M1 predicts 120 of 362 Before 1900 menus as 1900–1909 (33.1%), and 156 of 1,408 1900–1909 menus as Before 1900 (11.1%). Raw counts and row percentages reveal both the volume and relative frequency of adjacent-period errors.",
         "Colors are normalized within true-class rows; printed counts are unnormalized saved counts. A class boundary at 1900 does not imply an abrupt change in cuisine, and the matrix does not identify a causal source of errors.",
         "先看左边真实年代，再看上方模型猜的年代。1900年前有120份被猜成1900—1909年；反向有156份。两类大小不同，所以同时标数量和各自类别内的比例。", "Core: error analysis")

    # ML 4: positive M1 coefficients, top six per class, fixed x scale.
    stem, title = "ML_04_Top_Features", "Highest Positive Model Coefficients for Each Period"
    fig = canvas(title, "M1 Word TF-IDF + Linear SVM · top six saved features per class · coefficients are not probabilities")
    fs = features[features.model_id.eq("M1") & features["rank"].le(6)].copy()
    gs = fig.add_gridspec(2, 3, left=.10, right=.96, top=.80, bottom=.18, wspace=.45, hspace=.55)
    for i, period in enumerate(PERIODS):
        ax = fig.add_subplot(gs[i//3, i%3])
        f = fs[fs.period.eq(period)].sort_values("rank")
        bars = ax.barh(range(len(f)), f.coefficient, color=COLOR[period], height=.65)
        ax.set_yticks(range(len(f)), f.feature, fontsize=11); ax.invert_yaxis()
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in f.coefficient], padding=4, fontsize=10)
        ax.set_xlim(0, fs.coefficient.max()*1.18)
        ax.set_title(LABEL[period], color=COLOR[period], loc="left", weight="bold", fontsize=15)
        ax.set_xlabel("Positive coefficient", fontsize=11); grid(ax, "x")
    footer(fig, "Source: model/experiments/round3/runs/main/handoff/top_features.csv. Saved M1 ranks and coefficients; no refitting.\nHigh weights are classifier associations. They are not food-popularity estimates, causal effects, or per-menu contributions.")
    topword = fs[fs["rank"].eq(1)].set_index("period").loc[PERIODS, "feature"]
    save(fig, stem, title, ["round3/data/top_features.csv"],
         "The highest positive M1 feature for each class is " + "; ".join(f"{LABEL[p]}: {topword[p]}" for p in PERIODS) + ". These weights show associations used by the fitted classifier.",
         "A coefficient is not occurrence frequency, historical food popularity, a causal effect or a single-menu contribution. The plot preserves the source ranks; lexical oddities are not silently corrected.",
         "模型会给某些词较高的正权重，看到这些词时更偏向某一类。权重高不代表当年最流行，也不代表这个词单独决定预测；保留原始词形，不擅自把奇怪词改成菜名。", "Optional: model interpretation")

    # ML 5: name-match proxy, preserving unknown subset in the annotation.
    stem, title = "ML_05_Location_Comparison", "M1 Performance by Seen versus Unseen Location Name"
    fig = canvas(title, "Normalized location-name matching · descriptive test subsets · seen and unseen relative to final training")
    loc = locations[locations.model_id.eq("M1")].set_index("subset")
    ax = fig.add_axes([.09, .27, .83, .51])
    subs = ["seen_normalized_location", "unseen_normalized_location"]
    for offset, metric, label, color in [(-.17, "accuracy", "Accuracy", "#3477A5"), (.17, "macro_f1", "Macro-F1", "#C2842D")]:
        v = loc.loc[subs, metric]
        bars = ax.bar(np.arange(2)+offset, v, .34, label=label, color=color)
        ax.bar_label(bars, labels=[f"{val:.2%}" for val in v], padding=6, fontsize=17)
    ax.set_xticks(range(2), [f"Seen normalized location names\nn = {int(loc.loc[subs[0], 'n']):,}", f"Unseen normalized location names\nn = {int(loc.loc[subs[1], 'n']):,}"], fontsize=14)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score (%)"); ax.yaxis.set_major_formatter(PercentFormatter(1)); grid(ax)
    ax.legend(loc="upper right", ncols=2, frameon=False)
    fig.text(.09, .145, "Also in the test set: 42 unknown-name menus (4 classes); M1 accuracy 76.19%.", fontsize=13)
    footer(fig, "Source: model/experiments/round3/runs/main/handoff/location_proxy_comparison.csv. Unknown-name six-class Macro-F1 is not supplied.\nName matching is not entity-verified institution independence. Class composition and unresolved aliases can affect the gap.")
    gap = (loc.loc[subs[0], "accuracy"] - loc.loc[subs[1], "accuracy"])*100
    save(fig, stem, title, ["round3/data/location_proxy_comparison.csv"],
         f"M1 accuracy is 86.79% for seen normalized location names (n=2,324) and 67.55% for unseen names (n=1,023), a descriptive gap of {gap:.2f} percentage points. The other 42 menus have unknown location names and are reported separately.",
         "Location names are a string-match proxy, not verified institutions or a new institution-held-out split. Different class composition, aliases and other confounders prevent attributing the gap to location familiarity alone; unknown-name Macro-F1 is left missing as in the source.",
         "在训练数据里出现过的地点名称对应菜单，M1准确率86.79%；没出现过的为67.55%。但名字相同不一定是同一家机构，名字不同也可能是别名，因此不能宣称做了严格的跨机构泛化测试。另有42份地点未知，单独注明。", "Recommended: generalization limits")

    # Cases: original transcribed names, not fabricated scans or rewritten input.
    case_notes = {
        "C01": ("Shared correct prediction", "All three learning systems correctly predict Before 1900.", "A correct example does not establish a universal historical rule."),
        "C02": ("Later-period correct prediction", "All three learning systems correctly predict 1960 and After.", "A correct broad period does not mean the year 1980 was predicted."),
        "C03": ("Shared adjacent-period error", "All three learning systems assign this 1900 menu to Before 1900.", "The 1900 class boundary need not correspond to an abrupt culinary change."),
        "C04": ("Character model correct", "M3 is correct here; both word-based systems predict Before 1900.", "One case does not prove that character models are superior."),
        "C05": ("Word models correct", "M1 and M2 are correct here; M3 predicts Before 1900.", "This is the opposite disagreement to C04, not a model-wide conclusion."),
        "C06": ("Feature coverage failure", "All three learning systems misclassify this Greek-script menu as 1960 and After.", "The supplied case audit reports all-zero TF-IDF vectors for M1–M3; no language understanding can be inferred."),
    }
    selected_name_indices = {"C01": [1, 4, 22], "C02": [0, 4, 9], "C03": [1, 10, 12], "C04": [1, 5, 17], "C05": [2, 7, 18], "C06": [1, 5, 7]}
    excerpts = {}
    for case_id, case in cases.iterrows():
        originals = split_names((r3 / f"cases/{case_id}_menu_{case.menu_id}_original_names.txt").read_text(encoding="utf-8-sig"))
        excerpt = [originals[i] for i in selected_name_indices[case_id]]
        for name in excerpt: check(case_id + " original dish excerpt " + name, name in split_names(case.original_dish_names))
        excerpts[case_id] = excerpt

    def case_card(ax, case_id, detailed=False):
        case = cases.loc[case_id]
        f = 18 if detailed else 11.5
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        ax.axhline(.985, color=COLOR[case.true_period], linewidth=4)
        ax.text(0, .94, f"{case_id}  ·  Menu {case.menu_id}  ·  {case.true_year}", fontsize=f+3, weight="bold", va="top")
        ax.text(0, .85, f"Actual period: {LABEL[case.true_period]}", fontsize=f, weight="bold", color=COLOR[case.true_period])
        ax.text(0, .77, "SAVED PREDICTIONS", fontsize=f-1, color=MUTED, weight="bold")
        for i, model in enumerate(MODELS):
            pred = case[model+"_predicted_period"]
            correct = pred == case.true_period
            ax.text(0, .70-i*.065, model, fontsize=f, weight="bold", color=MUTED)
            ax.text(.15, .70-i*.065, LABEL[pred], fontsize=f)
            ax.text(.98, .70-i*.065, "correct" if correct else "incorrect", fontsize=f-1,
                    ha="right", color="#287B68" if correct else "#A65C35")
        ax.text(0, .405, "ORIGINAL TRANSCRIBED DISH EXCERPTS", fontsize=f-2, color=MUTED, weight="bold")
        excerpt = "\n".join(excerpts[case_id])
        # Each chosen original name is short enough to preserve spelling without truncation.
        ax.text(0, .355, excerpt, fontsize=f-1, va="top", linespacing=1.45)
        sentence = case_notes[case_id][1]
        ax.text(0, .155, textwrap.fill(sentence, 91 if detailed else 53), fontsize=f-1, va="top", linespacing=1.35)
        if detailed:
            ax.text(0, .035, textwrap.fill(case_notes[case_id][2], 115), fontsize=12, color=MUTED, va="top")

    stem, title = "ML_06_Representative_Cases", "Six Real Menus and Their Saved Predictions"
    fig = canvas(title, "Purposefully selected legacy-test cases · real transcribed dish names · no verified scans included", size=(20, 13))
    gs = fig.add_gridspec(2, 3, left=.055, right=.95, top=.825, bottom=.12, hspace=.19, wspace=.16)
    for i, case_id in enumerate(cases.index): case_card(fig.add_subplot(gs[i//3, i%3]), case_id)
    footer(fig, "Source: visualization/inputs/round3/cases/selected_cases.csv; case_predictions_long.csv; original_names.txt files.\nC06: the supplied case audit reports all-zero TF-IDF vectors for M1–M3. These six examples are not a random sample; no six-case accuracy is reported.")
    save(fig, stem, title, ["round3/cases/selected_cases.csv", "round3/cases/case_predictions_long.csv", "round3/cases/*_original_names.txt", "round3/REPRESENTATIVE_CASES_ZH.md", "round3/cases/scan_source_status.csv"],
         "C01 and C02 illustrate shared correct predictions, while C03 illustrates a shared adjacent-period error. C04 and C05 show opposite word/character disagreements; C06 exposes a feature-coverage failure reported in the supplied case audit.",
         "These are six purposefully chosen legacy-test cases with different duplicate groups, not a random performance sample. Dish excerpts are real transcribed names; no scan image has been verified. The C06 all-zero-feature claim is inherited from the supplied audit and was not independently re-run with Round 3 model binaries.",
         "六例包含猜对、共同猜错和模型意见不同。C06的1935年希腊字母菜单被三个模型都猜成1960年以后；交接材料记录其TF-IDF全零，说明输入词汇没有被特征系统覆盖，不能说模型理解了希腊语。", "Core: C01, C03, C04/C05 and C06")
    for case_id in cases.index:
        fig = canvas(f"{case_id}  {case_notes[case_id][0]}", "A real menu and its saved Round 3 predictions")
        case_card(fig.add_axes([.08, .12, .84, .70]), case_id, detailed=True)
        footer(fig, "Source: visualization/inputs/round3/cases. Text excerpts are transcriptions; no scan image is asserted.\nB0: Majority Classifier; M1: Word SVM; M2: Word Logistic Regression; M3: Character SVM. M2 was validation-preselected.")
        fig.savefig(out / f"Model_Figures/Cases/{case_id}_menu_{cases.loc[case_id,'menu_id']}.png", dpi=args.dpi)
        fig.savefig(out / f"Model_Figures/Cases/{case_id}_menu_{cases.loc[case_id,'menu_id']}.svg")
        plt.close(fig)

    # A portable, offline viewing page and an English findings file.
    findings = ["# Historical Menu Visualization Findings", "",
                "Project: Can Machine Learning Identify Historical Eras from Restaurant Menus?", "",
                "## Scope and evidence", "",
                "The unit is a whole menu, not a dish or menu image. EDA uses 16,940 eligible menu IDs spanning 1851–2015. "
                "All model metrics and predictions come unchanged from the supplied Round 3 CSVs (13,551 final-training menus; 3,389 legacy-test menus). "
                "The test set was inspected in Round 1, so this is exploratory evaluation. M2 was selected during validation; M1 is highlighted descriptively, not reselected using test performance.", "",
                "The final six classes are Before 1900, 1900–1909, 1910–1919, 1920–1939, 1940–1959 and 1960 and After. "
                "The three periods in the topic screenshots were preliminary examples. No models were trained or tuned for this visualization delivery.", ""]
    for rec in records:
        findings += [f"## {rec['stem']} — {rec['title']}", "", f"![{rec['title']}]({rec['path']}.png)", "",
                     "**Source files:** " + "; ".join(f"`{p}`" for p in rec["sources"]), "",
                     "**Findings:** " + rec["finding"], "", "**Interpretation limits:** " + rec["limit"], "",
                     "**Presentation use:** " + rec["recommended"], ""]
    findings += ["## Suggested presentation selection", "",
                 "Prioritize EDA_01 (coverage), EDA_02 (imbalance), ML_01 (overall performance), ML_03 (errors), ML_05 (limits of generalization), "
                 "and selected ML_06 individual case cards. Use EDA_03, EDA_04, EDA_05, ML_02 and ML_04 as supporting material as time permits. "
                 "For the team's 10-minute presentation, an example 3-minute visualization segment is 30 seconds on coverage and imbalance, "
                 "40 seconds on performance, 40 seconds on errors, 50 seconds on two cases, and 20 seconds on limitations. "
                 "This is an internal suggestion, not a prescribed presentation allocation.", "",
                 "## Reproducibility", "",
                 "Run `python visualization/build_eda_and_model_figures.py` from the extracted project root after installing "
                 "`requirements.txt`. Paths default to the packaged visualization/inputs directory. Optional flags: "
                 "`--source-root`, `--output-root`, `--dpi`. The code writes PNG and editable SVG figures, derived EDA tables, the findings file, "
                 "an offline index, and evidence checks. Original copied inputs are never modified.", "",
                 "Frequency ranking uses distinct menu IDs and exact normalized full dish names. Vocabulary selection takes the eight most "
                 "frequent ASCII alphabetic one-word full dish names, breaking ties alphabetically, and then counts exact whole-word tokens "
                 "anywhere in each menu. Line breaks are decoded explicitly from the supplied literal backslash-n representation. "
                 "The quartiles and boxplot outliers are calculated from individual menu lengths; saved medians, means and ranges are reconciled. "
                 "These are descriptive EDA calculations, not new model outcomes. EDA uses the full eligible collection and must not be "
                 "described as training-only analysis or used to justify tuning on the test set.", "",
                 "The supplied Round 3 case and source guides are retained under visualization/inputs/round3. Some describe upstream experiment paths "
                 "whose full training assets are not included in the handoff; only packaged files are required to rebuild these figures."]
    (out / "Visualization_Findings.md").write_text("\n".join(findings)+"\n", encoding="utf-8")
    (out / "Derived_Data/figure_catalog.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "Derived_Data/evidence_checks.json").write_text(json.dumps({"all_passed": all(c["passed"] for c in checks), "count": len(checks), "checks": checks}, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = []
    for p in sorted(source.rglob("*")):
        if p.is_file(): manifest.append({"file": p.relative_to(source).as_posix(), "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    (out / "Derived_Data/source_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out / "Derived_Data/build_environment.json").write_text(json.dumps({"python":platform.python_version(), "pandas":pd.__version__, "numpy":np.__version__, "matplotlib":matplotlib.__version__, "dpi":args.dpi}, indent=2), encoding="utf-8")
    sections = []
    for rec in records:
        sections.append(f'''<section id="{rec['stem']}"><p class="eyebrow">{rec['stem']}</p><h2>{html.escape(rec['title'])}</h2>
<p class="explain">{html.escape(rec['zh'])}</p><a href="{rec['path']}.png"><img loading="lazy" src="{rec['path']}.png" alt="{html.escape(rec['title'])}"></a>
<p>{html.escape(rec['finding'])}</p><p class="limit"><strong>Interpretation limit:</strong> {html.escape(rec['limit'])}</p>
<p><a href="{rec['path']}.png">高清 PNG</a> · <a href="{rec['path']}.svg">可编辑 SVG</a></p></section>''')
    nav = "".join(f'<a href="#{r["stem"]}">{r["stem"]}</a>' for r in records)
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>历史菜单年代识别 A 可视化交付</title><style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f6;color:#192e40;font-family:system-ui,"Microsoft YaHei",sans-serif;line-height:1.75}
header,main{max-width:1240px;margin:auto;padding:36px 40px}header{padding-top:60px}h1{font-size:38px;line-height:1.3}h2{font-size:25px;line-height:1.4}
.eyebrow{color:#3477a5;font-weight:700;letter-spacing:.05em}nav{display:flex;gap:12px;flex-wrap:wrap;margin:25px 0}a{color:#246d96}
section{background:white;padding:30px;margin-bottom:30px;border-radius:8px;scroll-margin-top:20px}img{display:block;width:100%;height:auto;border:1px solid #e1e7eb}
.explain{font-size:18px}.limit{color:#596a78;font-size:14px}footer{padding:25px 0;color:#596a78}@media(max-width:700px){header,main{padding:20px}section{padding:18px}h1{font-size:28px}}
</style><header><p class="eyebrow">DS4023 · A VISUALIZATION</p><h1>从历史菜单看年代识别</h1>
<p class="explain">你负责把菜单数据的特点、模型的表现和错误讲清楚。这份交付包含全部 11 张主图、6 张独立案例卡、英文结果说明、中文解读和可复现代码。</p>
<p>16,940 份有效菜单 · 1851–2015 年 · 六个历史时期 · 3,389 份旧测试集菜单</p>
<p>先读 组内整合使用 <a href="Visualization_Findings.md">英文图表发现</a>。本页可离线打开，点击图片查看原始高清尺寸。</p>
<p class="limit">M2 是验证阶段预选模型；M1 的旧测试集得分仅作描述性比较。原测试集曾在 Round 1 查看，本交付不训练模型、不制作 PPT，也不替代整组最终报告。</p><nav>'''+nav+'''</nav></header><main>'''+"".join(sections)+'''<footer>所有图表数字来自提供的数据与保存结果。源文件、派生统计和核对记录随交付包保留。</footer></main></html>'''
    (out / "index.html").write_text(page, encoding="utf-8")
    print(f"DONE: {len(records)} main figures, 6 individual case cards, {len(checks)} evidence checks passed.", flush=True)


if __name__ == "__main__":
    main()
