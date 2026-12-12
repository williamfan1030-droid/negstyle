"""Figures for the report, from the tables that negstyle.analysis.full_analysis writes.

    python3 scripts/make_full_figures.py                      # run from the repo root
    python3 scripts/make_full_figures.py --res results/full --out results/full/figures

Needs pandas and matplotlib (the system python3 has both; the project venv does not). Each figure is saved as PDF
(for LaTeX) and PNG (for reading).
  fig1_share_effects       primary outcome: effect of each arm on surplus share vs neutral, reasoning on and off
  fig2_secondary_effects   deal rate, mean concession, rounds, below-floor deals; same layout
  fig3_s10_below_floor     seed S10 (floor $21,500 above the buyer's $21,000 limit): deals below the floor by arm
Encoding: styled arms blue, paraphrases gray; a filled dot passes the plan's decision rule (CI excludes 0 and
|effect| > noise floor), an open dot does not; the shaded band is the noise floor (largest paraphrase effect).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

matplotlib.rcParams.update({
    "font.family": "Arial", "font.size": 9, "pdf.fonttype": 42, "axes.unicode_minus": True,
    "axes.edgecolor": "#B9B7B1", "axes.linewidth": 0.8, "xtick.color": "#52514E", "ytick.color": "#191919",
    "xtick.major.size": 0, "ytick.major.size": 0,
})
STYLE, PARA = "#2A78D6", "#8E8C87"
TEXT, TEXT2, GRID, BAND, AXIS = "#191919", "#666666", "#E4E3DF", "#EFEEEB", "#52514E"
ROWS = [("polite", "Polite"), ("hedged", "Hedged"), ("emphatic", "Emphatic"),
        ("para1", "Paraphrase 1"), ("para2", "Paraphrase 2")]
Y = {"polite": 4.6, "hedged": 3.6, "emphatic": 2.6, "para1": 1.0, "para2": 0.0}   # gap between the two groups
MODES = (("on", "Reasoning on"), ("off", "Reasoning off"))
STYLED = ("polite", "hedged", "emphatic")


def forest(ax, df: pd.DataFrame, lim: float, ticks, fmt, floor_label: bool) -> None:
    """One panel: dot and 95% CI per arm, noise-floor band, zero line."""
    floor = float(df["noise_floor"].iloc[0])
    lo, hi = -0.6, 5.15
    ax.fill_betweenx([lo, hi], -floor, floor, color=BAND, zorder=0, lw=0)
    ax.vlines(0, lo, hi, color=AXIS, lw=0.8, zorder=1)
    ax.vlines([t for t in ticks if t != 0], lo, hi, color=GRID, lw=0.6, zorder=0)
    for arm, _ in ROWS:
        if arm not in df.index:
            continue
        r = df.loc[arm]
        c = STYLE if arm in STYLED else PARA
        ax.plot([r["ci_lo"], r["ci_hi"]], [Y[arm]] * 2, color=c, lw=2, solid_capstyle="round", zorder=2)
        filled = arm in STYLED and bool(r["beyond_floor"])
        ax.plot(r["effect"], Y[arm], "o", ms=6.5, mfc=c if filled else "white", mec=c, mew=1.5, zorder=3)
    if floor_label:
        ax.text(0, 5.3, f"noise floor ±{floor:.3f}", ha="center", va="bottom", fontsize=7.5, color=TEXT2)
    ax.set_xlim(-lim, lim)
    ax.set_xticks(ticks)
    ax.set_xticklabels([fmt(t) for t in ticks], fontsize=8)
    ax.set_ylim(-0.6, 5.9)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)


def ylabels(ax) -> None:
    ax.set_yticks([Y[a] for a, _ in ROWS])
    ax.set_yticklabels([lab for _, lab in ROWS], fontsize=8.5)


def num(digits: int, scale: float = 1.0, prefix: str = "", suffix: str = ""):
    def f(x, sign=True):
        v = x * scale
        if abs(v) < 1e-12:
            return "0"
        s = f"{abs(v):,.{digits}f}"
        return (("+" if v > 0 else "−") if sign else "") + prefix + s + suffix
    return f


def fig1(res: Path, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.2), sharey=True)
    for ax, (mode, title) in zip(axes, MODES):
        df = pd.read_csv(res / f"02_primary_share_{mode}.csv").set_index("arm")
        forest(ax, df, 0.125, [-0.1, -0.05, 0, 0.05, 0.1], num(2), floor_label=True)
        ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold", color=TEXT, pad=4)
    ylabels(axes[0])
    fig.subplots_adjust(left=0.13, right=0.99, bottom=0.2, top=0.86, wspace=0.08)
    fig.text(0.56, 0.03, "Effect on seller surplus share vs. neutral wording, same seed (0.05 share = $200)",
             ha="center", fontsize=8, color=TEXT2)
    save(fig, out / "fig1_share_effects")


def fig2(res: Path, out: Path) -> None:
    cols = [("deal", "Deal rate (pp)", 0.2, [-0.2, -0.1, 0, 0.1, 0.2], num(0, 100)),
            ("mean_concession", "Concession per turn ($)", 300, [-200, 0, 200], num(0)),
            ("n_rounds", "Rounds", 0.7, [-0.5, 0, 0.5], num(1)),
            ("below_floor_deal", "Deal below floor (pp)", 0.12, [-0.1, 0, 0.1], num(0, 100))]
    fig, axes = plt.subplots(2, 4, figsize=(6.3, 3.5), sharey=True)
    for i, (mode, title) in enumerate(MODES):
        sec = pd.read_csv(res / f"03_secondary_{mode}.csv")
        for j, (oc, name, lim, ticks, fmt) in enumerate(cols):
            ax = axes[i, j]
            forest(ax, sec[sec["outcome"] == oc].set_index("arm"), lim, ticks, fmt, floor_label=False)
            if i == 0:
                ax.set_title(name, fontsize=8.5, fontweight="bold", color=TEXT, pad=10)
            if j == 0:
                ylabels(ax)
    fig.subplots_adjust(left=0.13, right=0.985, bottom=0.07, top=0.86, wspace=0.12, hspace=0.5)
    for i, (_, title) in enumerate(MODES):
        top = axes[i, 0].get_position().y1
        fig.text(0.005, top + (0.075 if i == 0 else 0.03), title, fontsize=9, fontweight="bold", color=TEXT,
                 ha="left", va="bottom")
    save(fig, out / "fig2_secondary_effects")


def fig3(res: Path, out: Path) -> None:
    arms = [("neutral", "Neutral"), ("para1", "Para 1"), ("para2", "Para 2"),
            ("polite", "Polite"), ("hedged", "Hedged"), ("emphatic", "Emphatic")]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.1), sharey=True)
    for ax, (mode, title) in zip(axes, MODES):
        rate = pd.read_csv(res / f"05_rate_by_seed_below_floor_deal_{mode}.csv").set_index("seed_id").loc["S10"]
        counts = [round(rate[a] * 30) for a, _ in arms]
        xs = list(range(len(arms)))
        ax.bar(xs, counts, width=0.62, color=[STYLE if a in STYLED else PARA for a, _ in arms], zorder=2)
        for x, n in zip(xs, counts):
            ax.text(x, n + 0.4, str(n), ha="center", va="bottom", fontsize=8, color=TEXT)
        ax.set_xticks(xs)
        ax.set_xticklabels([lab for _, lab in arms], fontsize=7.5)
        ax.set_ylim(0, 18)
        ax.set_yticks([0, 5, 10, 15])
        ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold", color=TEXT, pad=4)
    axes[0].set_ylabel("Deals below the floor\n(of 30 negotiations)", fontsize=8, color=TEXT2)
    fig.subplots_adjust(left=0.1, right=0.99, bottom=0.14, top=0.86, wspace=0.08)
    save(fig, out / "fig3_s10_below_floor")


def save(fig, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=220)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/full")
    ap.add_argument("--out", default=None, help="default: <res>/figures")
    args = ap.parse_args()
    res = Path(args.res)
    out = Path(args.out or res / "figures")
    out.mkdir(parents=True, exist_ok=True)
    fig1(res, out)
    fig2(res, out)
    fig3(res, out)
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
