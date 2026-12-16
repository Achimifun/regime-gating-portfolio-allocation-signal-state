# -*- coding: utf-8 -*-
"""analysis nature-figure（Nature analysis）analysis。

analysis：
- apply_publication_style：analysis/analysis、analysis、analysis（pdf.fonttype=42）；
- analysis 8pt analysis 1pt analysis；
- hero panel + analysis；analysis；
- analysis（n、analysis、analysis）analysis；
- analysis require_matplotlib_panel_alignment() analysis。

analysis：analysis，analysis + analysis/analysis，
analysis，analysis nature-figure analysis「analysis + analysis」analysis。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

SKILL = Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"
if SKILL.exists():
    sys.path.insert(0, str(SKILL))
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except Exception:  # analysis，analysis
    require_matplotlib_panel_alignment = None

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
if not (RES / "exp_ashare_active").is_dir():
    RES = ROOT / "original_868_results" / "experiment"
SYS = ROOT / "syseng" / "results"
if not (SYS / "year_level.csv").is_file():
    SYS = ROOT / "original_868_results" / "analysis"
FIG = ROOT / "syseng" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# ---------------- analysis（nature-figure python analysis） ----------------
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Arial", "DejaVu Sans"]
plt.rcParams["svg.fonttype"] = "none"      # SVG analysis
plt.rcParams["pdf.fonttype"] = 42          # PDF analysis TrueType，analysis
plt.rcParams["font.size"] = 8
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.linewidth"] = 1.0
plt.rcParams["legend.frameon"] = False
plt.rcParams["axes.grid"] = False          # nature analysis：analysis
plt.rcParams["xtick.direction"] = "out"
plt.rcParams["ytick.direction"] = "out"
plt.rcParams["savefig.bbox"] = "tight"

INK = "#272727"        # analysis（analysis）
MID = "#767676"        # analysis
LIGHT = "#CFCECE"      # analysis
PALE = "#E8E8E8"
BAND = {0: "#EDEDED", 1: "#CFCFCF", 2: "#A9A9A9"}

MODEL_CN = {
    "expert_low_vol": "Lowanalysis", "risk_parity": "analysis", "gate_active": "analysis",
    "expert_reversal": "analysis", "gbrt": "analysis", "ridge": "analysis",
    "static_experts": "analysis", "expert_low_turnover": "Lowanalysis",
    "expert_momentum": "analysis", "expert_low_beta": "Low beta analysis",
}
STATE_CN = {"mkt_ret_12m": "12 analysis", "mkt_vol_6m": "6 analysis",
            "mkt_drawdown_1y": "1 analysis", "cs_disp": "Cross-sectional dispersion"}


def panel_label(ax, lab, dx=-26, dy=6):
    ax.annotate(lab, xy=(0, 1), xycoords="axes fraction",
                xytext=(dx, dy), textcoords="offset points",
                fontsize=9, fontweight="bold", color=INK, va="bottom")


def align_gate(fig, name):
    if require_matplotlib_panel_alignment is None:
        return
    try:
        require_matplotlib_panel_alignment(
            fig, json_out=str(FIG / f"{name}.alignment.json"),
            overlay_svg=str(FIG / f"{name}.alignment.svg"),
            tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=False)
        print(f"  [{name}] analysis：analysis")
    except Exception as exc:  # noqa: BLE001
        print(f"  [{name}] analysis：{type(exc).__name__} {exc}")


def export(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.svg")
    fig.savefig(FIG / f"{name}.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- analysis 1
def fig_regime():
    idx = pd.read_parquet(ROOT / "data" / "index_daily.parquet")
    d = idx[["ym_period_str", "mkt_ret", "mkt_ret_12m", "mkt_vol_6m"]].copy()
    d["date"] = pd.to_datetime(d["ym_period_str"] + "-01")
    d = d.dropna(subset=["mkt_ret_12m"]).reset_index(drop=True)
    d["state"] = pd.qcut(d["mkt_ret_12m"].rank(method="first"), 3, labels=False)
    d["cum"] = (1 + d["mkt_ret"]).cumprod()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 4.1), sharex=True,
                                   gridspec_kw={"height_ratios": [2.2, 1.0], "hspace": 0.14})
    for ax in (ax1, ax2):
        start = 0
        for i in range(1, len(d)):
            if d["state"].iloc[i] != d["state"].iloc[start] or i == len(d) - 1:
                ax.axvspan(d["date"].iloc[start], d["date"].iloc[i],
                           color=BAND[d["state"].iloc[start]], lw=0, zorder=0)
                start = i
    ax1.plot(d["date"], d["cum"], color=INK, lw=1.0, zorder=3)
    ax1.axvline(pd.Timestamp("2014-01-01"), color=INK, ls=(0, (4, 2)), lw=0.9, zorder=4)
    ax1.annotate("analysis", xy=(pd.Timestamp("2014-01-01"), 0.05),
                 xycoords=("data", "axes fraction"), xytext=(4, 0),
                 textcoords="offset points", fontsize=7.5, color=INK)
    ax1.set_ylabel("analysis\n（2006 analysis 1 analysis = 1）", fontsize=8)
    ax1.set_ylim(0, d["cum"].max() * 1.1)
    ax1.legend(handles=[Patch(facecolor=BAND[s], edgecolor="none",
                              label=l) for s, l in
                        [(0, "analysis 1：Lowanalysis"), (1, "analysis 2：Mediumanalysis"), (2, "analysis 3：Highanalysis")]],
               fontsize=7.5, ncol=3, loc="upper left", handlelength=1.1,
               columnspacing=1.0, borderpad=0)
    ax2.plot(d["date"], d["mkt_vol_6m"], color=INK, lw=1.0, zorder=3)
    ax2.axvline(pd.Timestamp("2014-01-01"), color=INK, ls=(0, (4, 2)), lw=0.9, zorder=4)
    ax2.set_ylabel("6 analysis\n（analysis）", fontsize=8)
    ax2.set_xlabel("analysis", fontsize=8)
    panel_label(ax1, "a")
    panel_label(ax2, "b")
    align_gate(fig, "fig_regime")
    export(fig, "fig_regime")


# ---------------------------------------------------------------- analysis 2
def fig_significance():
    sig = pd.read_csv(RES / "exp_ashare_active" / "significance_table.csv")
    d = sig[sig["metric"] == "sharpe"].copy()
    d["name"] = d["model"].map(MODEL_CN).fillna(d["model"])
    d = d.sort_values("diff_vs_benchmark").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for i, (_, r) in enumerate(d.iterrows()):
        focal = r["model"] == "gate_active"
        ax.plot([r["ci_lo"], r["ci_hi"]], [i, i], color=INK if focal else MID,
                lw=1.6 if focal else 1.0, solid_capstyle="butt", zorder=2)
        ax.plot(r["diff_vs_benchmark"], i, marker="D" if focal else "o",
                ms=5.2 if focal else 4.2, mfc=INK if focal else "white",
                mec=INK if focal else MID, mew=1.0, zorder=3)
    ax.axvline(0, color=LIGHT, lw=1.0, zorder=1)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(d["name"], fontsize=8)
    ax.set_xlabel("analysis", fontsize=8)
    ax.set_ylim(-0.7, len(d) - 0.3)
    g = d[d["model"] == "gate_active"].iloc[0]
    ax.text(0.985, 0.135,
            f"analysis（analysis）：{g['diff_vs_benchmark']:+.3f}，"
            f"Holm $p$ = {g['holm_p']:.3f}",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7.5, color=INK)
    ax.text(0.985, 0.02, "n = 12 analysis；analysis 95% analysis",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=MID)
    export(fig, "fig_significance")


# ---------------------------------------------------------------- analysis 3
def fig_threshold():
    me = json.loads((SYS / "marginal_effects.json").read_text(encoding="utf-8"))
    rows = [("analysis（analysis）", me["gamma1"], me["theta1"], me["p1"]),
            ("analysis（analysis）", me["gamma2"], me["theta2"], me["p2"])]
    fig, ax = plt.subplots(figsize=(5.4, 2.3))
    for i, (lab, gam, th, p) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([th * 1e4, gam * 1e4], [y, y], color=LIGHT, lw=1.2, zorder=1)
        ax.plot(gam * 1e4, y, marker="o", ms=5.0, mfc="white", mec=INK, mew=1.1, zorder=3)
        ax.plot(th * 1e4, y, marker="s", ms=5.0, mfc=MID, mec=MID, zorder=3)
        ax.annotate(f"$\\hat\\Gamma$ = {gam * 1e4:.2f}", xy=(gam * 1e4, y), xytext=(-2, 7),
                    textcoords="offset points", ha="right", fontsize=7.5, color=INK)
        ax.annotate(f"$\\Theta$ = {th * 1e4:.2f}", xy=(th * 1e4, y), xytext=(2, -11),
                    textcoords="offset points", ha="left", fontsize=7.5, color=MID)
        ax.annotate(f"analysis {(gam - th) * 1e4:+.2f}，$p$ = {p:.3f}",
                    xy=(0.985, y), xycoords=("axes fraction", "data"),
                    ha="right", va="center", fontsize=7.5, color=MID)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8)
    ax.set_xlabel(r"analysis（$\times10^{-4}$）", fontsize=8)
    ax.set_xlim(0, 10.2)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.text(0.985, 1.06, r"analysis：$\hat\Gamma$　analysis：$\Theta$（analysis 95% analysis）",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=MID)
    export(fig, "fig_threshold")


# ---------------------------------------------------------------- analysis 4
def fig_determinants():
    yr = pd.read_csv(SYS / "year_level.csv")
    det = pd.read_csv(SYS / "determinants_year.csv")
    rho = float(det.loc[det["Variable"].str.startswith("analysis"), "analysis"].iloc[0])
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    ax.scatter(yr["mkt_vol_yr"], yr["sharpe_diff"], s=22, facecolors="none",
               edgecolors=INK, linewidths=0.9, zorder=3)
    offs = {2014: (-24, -2), 2016: (-4, 6), 2017: (-20, -10), 2021: (4, -10),
            2020: (4, 4), 2018: (4, 4), 2019: (3, 4), 2022: (4, -10),
            2024: (4, 4), 2025: (4, -10), 2023: (4, -10), 2015: (-20, 2)}
    for _, r in yr.iterrows():
        dx, dy = offs.get(int(r["year"]), (4, 4))
        ax.annotate(int(r["year"]), (r["mkt_vol_yr"], r["sharpe_diff"]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=6.8, color=MID)
    q = pd.qcut(yr["mkt_vol_yr"], 3, labels=False)
    gm = yr.groupby(q)["sharpe_diff"].mean()
    xs = yr.groupby(q)["mkt_vol_yr"].mean()
    ax.plot(xs, gm, color=INK, lw=1.1, marker="D", ms=4.2, mfc=INK, zorder=4)
    ax.axhline(0, color=LIGHT, lw=1.0, zorder=1)
    ax.set_xlabel("analysis（analysis）", fontsize=8)
    ax.set_ylabel("analysis−analysis", fontsize=8)
    ax.set_ylim(yr["sharpe_diff"].min() - 0.06, yr["sharpe_diff"].max() + 0.07)
    ax.annotate(f"analysis：analysis　Spearman $\\rho$ = {rho:.3f}",
                xy=(0.5, 1.02), xycoords="axes fraction", ha="center",
                fontsize=7, color=MID)
    export(fig, "fig_determinants")


# ---------------------------------------------------------------- analysis 5
def fig_marginal():
    cost = pd.read_csv(SYS / "marginal_cost_levels.csv")
    states = pd.read_csv(SYS / "marginal_states_levels.csv")
    train = pd.read_csv(SYS / "marginal_train_levels.csv")
    me = json.loads((SYS / "marginal_effects.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5))
    ax = axes[0]
    ax.plot(cost["cost_bps"], cost["sharpe_diff"], color=INK, lw=1.0,
            marker="o", ms=3.6, mfc="white", mec=INK, mew=0.9)
    xs = np.linspace(0, 60, 40)
    ax.plot(xs, me["cost"]["level_0bp"] + me["cost"]["beta"] * xs,
            color=MID, lw=0.9, ls=(0, (3, 2)))
    be = me["cost"]["breakeven_bps"]
    ax.axvline(min(be, 60), color=LIGHT, lw=0.9, ls=(0, (1, 2)))
    ax.annotate(f"analysis ≈ {be:.0f} bp", xy=(0.97, 0.06), xycoords="axes fraction",
                ha="right", va="bottom", fontsize=7, color=MID)
    ax.set_xlabel("analysis（analysis）", fontsize=8)
    ax.set_ylabel("analysis−analysis", fontsize=8)
    panel_label(ax, "a", dx=-24)

    ax = axes[1]
    ax.bar(states["n_states"].astype(str), states["sharpe_diff"], width=0.5,
           facecolor=LIGHT, edgecolor=INK, lw=0.9)
    for x, v in zip(states["n_states"].astype(str), states["sharpe_diff"]):
        ax.annotate(f"{v:+.3f}", xy=(x, v), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=7, color=INK)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("analysis", fontsize=8)
    ax.set_ylabel("analysis−analysis", fontsize=8)
    ax.set_ylim(0, max(states["sharpe_diff"]) * 1.25)
    panel_label(ax, "b", dx=-22)

    ax = axes[2]
    ax.plot(train["train_years"], train["sharpe_diff"], color=INK, lw=1.0,
            marker="s", ms=3.6, mfc="white", mec=INK, mew=0.9)
    ax.axhline(0, color=LIGHT, lw=0.9)
    ax.set_xticks(train["train_years"])
    ax.set_xlabel("analysis（analysis）", fontsize=8)
    ax.set_ylabel("analysis−analysis", fontsize=8)
    panel_label(ax, "c", dx=-22)

    fig.subplots_adjust(wspace=0.42)
    align_gate(fig, "fig_marginal")
    export(fig, "fig_marginal")


# ---------------------------------------------------------------- analysis 6
def fig_robustness():
    e10 = pd.read_csv(RES / "robustness" / "e10_block_length.csv")
    sd = pd.read_csv(SYS / "state_definition.csv").sort_values("sharpe_diff").reset_index(drop=True)
    yr = pd.read_csv(SYS / "year_level.csv")
    yr["period"] = np.where(yr["year"] <= 2019, "2014--2019", "2020--2025")
    sub = yr.groupby("period")["sharpe_diff"].mean()

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.6))
    ax = axes[0]
    ax.plot(e10["block_months"], e10["p1"], color=INK, lw=1.0, marker="o",
            ms=3.6, mfc="white", mec=INK, mew=0.9)
    ax.plot(e10["block_months"], e10["p2"], color=MID, lw=1.0, ls=(0, (3, 2)),
            marker="s", ms=3.4, mfc=MID, mec=MID)
    ax.axhline(0.05, color=LIGHT, lw=1.0, ls=(0, (1, 2)))
    ax.annotate("5% analysis", xy=(0.72, 0.051), xycoords=("axes fraction", "data"),
                fontsize=7, color=MID)
    ax.annotate("analysis", xy=(3, e10["p1"].iloc[0]), xytext=(4, 3),
                textcoords="offset points", fontsize=7, color=INK)
    ax.annotate("analysis", xy=(24, e10["p2"].iloc[-1]), xytext=(-14, 4),
                textcoords="offset points", fontsize=7, color=MID)
    ax.set_xticks([3, 6, 12, 24])
    ax.set_xlabel("analysis（analysis）", fontsize=8)
    ax.set_ylabel("analysis $p$ analysis", fontsize=8)
    panel_label(ax, "a", dx=-24)

    ax = axes[1]
    yy = np.arange(len(sd))
    ax.plot(sd["sharpe_diff"], yy, marker="o", ms=3.8, mfc="white", mec=INK,
            mew=0.9, color=INK, lw=0, zorder=3)
    for y_i, v in zip(yy, sd["sharpe_diff"]):
        ax.plot([0, v], [y_i, y_i], color=LIGHT, lw=1.0, zorder=1)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(yy)
    ax.set_yticklabels([f"{STATE_CN.get(v, v)}（$S$={int(s)}）"
                        for v, s in zip(sd["state_var"], sd["n_states"])], fontsize=6.8)
    ax.set_xlabel("analysis−analysis", fontsize=8)
    ax.set_ylim(-0.6, len(sd) - 0.4)
    panel_label(ax, "b", dx=-22)

    ax = axes[2]
    order = ["2014--2019", "2020--2025"]
    vals = [sub[o] for o in order]
    ax.bar(order, vals, width=0.45, facecolor=LIGHT, edgecolor=INK, lw=0.9)
    for o, v in zip(order, vals):
        ax.annotate(f"{v:+.3f}", xy=(o, v), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=7, color=INK)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("analysis", fontsize=8)
    ax.set_ylabel("analysis−analysis", fontsize=8)
    ax.set_ylim(0, max(vals) * 1.3)
    panel_label(ax, "c", dx=-22)

    fig.subplots_adjust(wspace=0.46)
    align_gate(fig, "fig_robustness")
    export(fig, "fig_robustness")


if __name__ == "__main__":
    fig_regime()
    fig_significance()
    fig_threshold()
    fig_determinants()
    fig_marginal()
    fig_robustness()
    print("analysis：", sorted(p.name for p in FIG.glob("fig_*.pdf")))
