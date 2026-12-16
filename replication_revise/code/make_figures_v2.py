"""Regenerate the six manuscript figures from the full-sample results."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

BASE = Path("/Users/yilewang/workspace/10-projects/29-resubmit/analysis")
OUT = Path("/Users/yilewang/workspace/10-projects/29-resubmit/manuscript/figures")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"],
    "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
    "font.size": 11, "axes.labelsize": 12, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 9, "axes.linewidth": 1.2, "axes.edgecolor": "black",
    "xtick.direction": "in", "ytick.direction": "in", "xtick.major.width": 1.1,
    "ytick.major.width": 1.1, "pdf.fonttype": 42, "ps.fonttype": 42,
    "figure.facecolor": "white", "axes.facecolor": "white",
})

NAVY = "#1f3b73"
TEAL = "#2a9d8f"
ORANGE = "#e76f51"
GREY = "#6c757d"
LIGHT = "#d9d9d9"


def style(ax, grid=True):
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(1.2)
    if grid:
        ax.grid(True, linestyle=":", linewidth=0.6, color="#c8c8c8", alpha=0.9)
        ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# Fig 1: market environment
# --------------------------------------------------------------------------
idx = pd.read_parquet(BASE / "data_full_ak" / "index_daily.parquet")
idx["date"] = pd.to_datetime(idx["ym"].astype(str) + "-01")
idx = idx.sort_values("date").reset_index(drop=True)
idx = idx[idx["date"] >= "2006-01-01"].reset_index(drop=True)
cum = (1 + idx["mkt_ret"]).cumprod()
idx["mkt_cum_norm"] = cum / cum.iloc[0]
states = pd.qcut(idx["mkt_ret_12m"].rank(method="first"), 3, labels=False)

fig, axes = plt.subplots(2, 1, figsize=(9.2, 5.4), sharex=True, gridspec_kw={"height_ratios": [1.35, 1]})
shade = ["#bcd2e8", "#e6e6e6", "#f3c6a5"]
labels = ["Regime 1: low return", "Regime 2: medium return", "Regime 3: high return"]
ax = axes[0]
# contiguous shading
start = 0
for i in range(1, len(idx) + 1):
    if i == len(idx) or states.iloc[i] != states.iloc[start]:
        ax.axvspan(idx["date"].iloc[start], idx["date"].iloc[i - 1], color=shade[int(states.iloc[start])], alpha=0.75, lw=0)
        start = i
ax.plot(idx["date"], idx["mkt_cum_norm"], color="black", lw=1.3)
ax.axvline(pd.Timestamp("2014-01-01"), color="black", ls="--", lw=1.1)
ax.text(pd.Timestamp("2014-04-01"), 11.0, "Rolling test window", fontsize=9, fontweight="bold")
ax.set_ylabel("Cumulative market return\n(Jan 2006 = 1)")
ax.legend(handles=[Patch(facecolor=shade[i], edgecolor="none", label=labels[i]) for i in range(3)],
          loc="upper center", bbox_to_anchor=(0.5, 1.10), ncol=3, frameon=False, handlelength=1.4)
style(ax)
ax.text(0.01, 0.95, "(a)", transform=ax.transAxes, fontsize=13, fontweight="bold", va="top")
ax = axes[1]
ax.plot(idx["date"], idx["mkt_vol_6m"], color=NAVY, lw=1.3)
ax.axvline(pd.Timestamp("2014-01-01"), color="black", ls="--", lw=1.1)
ax.set_ylabel("6-month market volatility\n(annualized)")
ax.set_xlabel("Year")
ax.set_ylim(bottom=0)
style(ax)
ax.text(0.01, 0.95, "(b)", transform=ax.transAxes, fontsize=13, fontweight="bold", va="top")
fig.align_ylabels(axes)
save(fig, "fig1_market_environment")

# --------------------------------------------------------------------------
# Fig 2: Sharpe differences
# --------------------------------------------------------------------------
sig = json.load(open(BASE / "results_full" / "annual_full5203" / "significance.json"))
pairs = dict(sig["sharpe"]["pairs"])
pairs["gate_absolute"] = {"diff": 0.4886, "ci_lo": 0.3259, "ci_hi": 0.6925}
name_map = {
    "gate_active": "Gated (active target)", "gate_absolute": "Gated (absolute target)",
    "expert_low_vol": "Low-volatility expert", "risk_parity": "Risk parity",
    "expert_low_turnover": "Low-turnover expert", "static_experts": "Static expert combination",
    "expert_reversal": "Reversal expert", "ridge": "Ridge regression", "gbrt": "Gradient boosting",
    "equal_weight": "Equal-weight benchmark", "expert_low_beta": "Low-beta expert",
    "expert_momentum": "Momentum expert",
}
items = [(name_map[k], v["diff"], v["ci_lo"], v["ci_hi"], k) for k, v in pairs.items() if k != "equal_weight"]
items.sort(key=lambda x: x[1])
fig, ax = plt.subplots(figsize=(7.4, 5.6))
y = np.arange(len(items))
for i, (name, d, lo, hi, key) in enumerate(items):
    color = NAVY if key == "gate_active" else (TEAL if key == "gate_absolute" else GREY)
    marker = "D" if key.startswith("gate") else "o"
    ms = 7 if key.startswith("gate") else 5
    ax.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt=marker, color=color, ecolor=color,
                elinewidth=1.6, capsize=3, markersize=ms, markerfacecolor=color, zorder=3)
ax.axvline(0, color="black", lw=1, ls="-")
ax.set_yticks(y)
ax.set_yticklabels([x[0] for x in items])
ax.set_xlabel("Annual Sharpe difference vs equal-weight benchmark")
style(ax)
ax.text(-0.34, 1.02, "(a)", transform=ax.transAxes, fontsize=13, fontweight="bold")
save(fig, "fig2_sharpe_diff")

# --------------------------------------------------------------------------
# Fig 3: annual volatility vs Sharpe difference
# --------------------------------------------------------------------------
w = pd.read_csv(BASE / "results_full" / "window_metrics_full5203.csv")
gt = w[w.model == "gate_active"].groupby("test_year")["sharpe"].mean()
ew = w[w.model == "equal_weight"].groupby("test_year")["sharpe"].mean()
diff = (gt - ew).loc[2014:2025]
env = idx.set_index("date").copy()
env["year"] = env.index.year
ann = env.groupby("year").agg(vol=("mkt_ret", lambda x: x.std() * np.sqrt(12)))
df = pd.DataFrame({"diff": diff}).join(ann, how="inner").loc[2014:2025]
fig, ax = plt.subplots(figsize=(6.6, 5.0))
ax.scatter(df["vol"], df["diff"], s=42, color=NAVY, edgecolor="white", linewidth=0.8, zorder=3)
offsets = {2014: (4, 4), 2015: (4, 4), 2016: (6, 2), 2017: (6, -12), 2018: (-34, -10),
           2019: (4, 4), 2020: (4, 4), 2021: (-42, 2), 2022: (4, 4), 2023: (4, 4),
           2024: (4, 4), 2025: (4, 4)}
for yr, row in df.iterrows():
    ax.annotate(str(yr), (row["vol"], row["diff"]), xytext=offsets.get(yr, (4, 4)),
                textcoords="offset points", fontsize=9, fontweight="bold", color="#333333")
ax.axhline(0, color="black", lw=0.9)
# tercile means
q = pd.qcut(df["vol"], 3, labels=False)
means = df.groupby(q).mean(numeric_only=True)
ax.plot(means["vol"], means["diff"], color=ORANGE, lw=1.8, marker="s", markersize=6, markerfacecolor="white", markeredgewidth=1.5, zorder=2)
ax.set_xlabel("Annual market volatility (annualized)")
ax.set_ylabel("Gated minus equal-weight Sharpe difference")
style(ax)
ax.text(0.55, 0.94, r"Spearman $\rho=-0.259$ ($p=0.417$)", transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")
save(fig, "fig3_vol_vs_diff")

# --------------------------------------------------------------------------
# Fig 4: complementarity statistics
# --------------------------------------------------------------------------
cats = ["First order", "Second order\n(volatility)", "Second order\n(vol + corr)"]
gamma = [4.714e-4, 6.042e-5, 2.473e-3]
theta = [4.103e-4, 6.069e-4, 6.101e-3]
pv = [0.042, 0.464, 0.315]
x = np.arange(len(cats))
fig, ax = plt.subplots(figsize=(7.2, 4.8))
wbar = 0.34
ax.bar(x - wbar / 2, gamma, width=wbar, color=NAVY, edgecolor="black", linewidth=0.8, hatch="///", label=r"Statistic $\hat{\Gamma}$", zorder=3)
ax.bar(x + wbar / 2, theta, width=wbar, color=LIGHT, edgecolor="black", linewidth=0.8, label=r"Noise floor $\Theta$", zorder=3)
for i in range(len(cats)):
    ax.text(x[i] - wbar / 2, gamma[i] * 1.35, f"{gamma[i]:.2e}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.text(x[i] + wbar / 2, theta[i] * 1.35, f"{theta[i]:.2e}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    yp = {0: 2.8e-3, 1: 2.8e-3, 2: 2.2e-2}[i]
    ax.text(x[i], yp, f"p = {pv[i]:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
ax.set_yscale("log")
ax.set_ylim(2e-5, 4e-2)
ax.set_xticks(x)
ax.set_xticklabels(cats)
ax.set_ylabel("Statistic (log scale)")
ax.legend(loc="upper left", frameon=False, ncol=1)
style(ax)
save(fig, "fig4_complementarity")

# --------------------------------------------------------------------------
# Fig 5: marginal effects
# --------------------------------------------------------------------------
bps = np.array([0, 5, 10, 20, 30, 50])
gd = np.array([0.361, 0.354, 0.348, 0.334, 0.320, 0.293])
fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6))
ax = axes[0]
ax.plot(bps, gd, "o-", color=NAVY, lw=1.6, markersize=5.5, markerfacecolor="white", markeredgewidth=1.4)
coef = np.polyfit(bps, gd, 1)
xs = np.linspace(0, 60, 100)
ax.plot(xs, np.polyval(coef, xs), ls="--", color=GREY, lw=1.3)
ax.axhline(0, color="black", lw=0.8)
ax.set_xlim(-2, 55)
ax.set_ylim(0.20, 0.38)
ax.set_xlabel("One-way transaction cost (bp)")
ax.set_ylabel("Sharpe difference vs equal weight")
style(ax)
ax.text(-0.18, 1.05, "(a)", transform=ax.transAxes, fontsize=13, fontweight="bold")
ax = axes[1]
ss = pd.read_csv(BASE / "results_full" / "states_3seeds_full.csv").groupby("S")[["sharpe", "mean_active"]].mean()
ax.bar([str(s) for s in ss.index], ss["mean_active"] * 100, color=[LIGHT, NAVY, "#9fb3d1"], edgecolor="black", linewidth=0.8, zorder=3)
for i, (s, row) in enumerate(ss.iterrows()):
    ax.text(i, row["mean_active"] * 100 + 0.15, f"{row['mean_active']*100:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_xlabel("Number of regimes, S")
ax.set_ylabel("Mean active return (%)")
ax.set_ylim(0, 8)
style(ax)
ax.text(-0.18, 1.05, "(b)", transform=ax.transAxes, fontsize=13, fontweight="bold")
ax = axes[2]
tt = pd.read_csv(BASE / "results_full" / "train_3seeds_full.csv").groupby("train_years")["sharpe"].mean()
ax.bar([str(t) for t in tt.index], tt.values, color=[LIGHT, NAVY, "#9fb3d1"], edgecolor="black", linewidth=0.8, zorder=3)
for i, (t, v) in enumerate(tt.items()):
    ax.text(i, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.axhline(0.523, color=GREY, ls=":", lw=1.1)
ax.set_xlabel("Training-window length (years)")
ax.set_ylabel("Gated Sharpe ratio")
ax.set_ylim(0.6, 0.95)
style(ax)
ax.text(-0.18, 1.05, "(c)", transform=ax.transAxes, fontsize=13, fontweight="bold")
fig.tight_layout()
save(fig, "fig5_marginal_effects")

# --------------------------------------------------------------------------
# Fig 6: robustness
# --------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.7))
ax = axes[0]
blocks = [3, 6, 12, 24]
p1 = [0.010, 0.032, 0.042, 0.038]
p2 = [0.408, 0.420, 0.464, 0.492]
p3 = [0.149, 0.178, 0.300, 0.322]
ax.plot(blocks, p1, "o-", color=NAVY, lw=1.5, markersize=5.5, label="First order")
ax.plot(blocks, p2, "s--", color=GREY, lw=1.3, markersize=5, label="Second order (vol)")
ax.plot(blocks, p3, "d:", color=ORANGE, lw=1.3, markersize=5, label="Second order (vol+corr)")
ax.axhline(0.05, color="black", ls=":", lw=1.0)
ax.set_xlabel("Block-bootstrap length (months)")
ax.set_ylabel("Threshold-test p-value")
ax.set_xticks(blocks)
ax.set_ylim(0, 0.55)
ax.legend(loc="upper left", frameon=False, fontsize=8)
style(ax)
ax.text(-0.18, 1.05, "(a)", transform=ax.transAxes, fontsize=13, fontweight="bold")
ax = axes[1]
r = pd.read_csv(BASE / "results_full" / "regimedef_full.csv")
r["diff"] = r["sharpe"] - 0.523
rr = r.groupby(["variable", "S"])["diff"].mean().reset_index()
labels = {"mkt_ret_12m": "12M return", "mkt_vol_6m": "6M volatility", "mkt_drawdown_1y": "1Y drawdown", "cs_disp": "CS dispersion"}
rr["lab"] = rr["variable"].map(labels) + " (S=" + rr["S"].astype(str) + ")"
rr = rr.sort_values("diff")
ax.barh(range(len(rr)), rr["diff"], color=NAVY, edgecolor="black", linewidth=0.6, zorder=3)
ax.set_yticks(range(len(rr)))
ax.set_yticklabels(rr["lab"], fontsize=8.5)
ax.axvline(0.348, color=ORANGE, ls=":", lw=1.2)
ax.set_xlabel("Sharpe difference vs equal weight")
style(ax)
ax.text(-0.25, 1.05, "(b)", transform=ax.transAxes, fontsize=13, fontweight="bold")
ax = axes[2]
subs = ["2014--2019", "2020--2025"]
vals = [0.504, 0.192]
ax.bar(subs, vals, color=[NAVY, "#9fb3d1"], edgecolor="black", linewidth=0.8, zorder=3, width=0.55)
for i, v in enumerate(vals):
    ax.text(i, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.set_ylabel("Sharpe difference vs equal weight")
ax.set_ylim(0, 0.60)
style(ax)
ax.text(-0.18, 1.05, "(c)", transform=ax.transAxes, fontsize=13, fontweight="bold")
fig.tight_layout()
save(fig, "fig6_robustness")

print("figures written to", OUT)
