r"""analysis（CSV analysis LaTeX analysis）。

analysis ``output/rac-map-theory/tables/``：
- ``table2_main.csv`` / ``table2_main.tex``       analysis
- ``table3_significance.csv`` / ``.tex``          analysis
- ``table4_gamma.csv`` / ``.tex``                 analysis
- ``table5_oracle.csv`` / ``.tex``                Oracle analysis
- ``table6_states.csv`` / ``.tex``                analysis
- ``table7_experts.csv`` / ``.tex``               analysis
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
if not (RESULTS / "exp_ashare_active").is_dir():
    RESULTS = ROOT / "original_868_results" / "experiment"
OUT = ROOT / "tables"
OUT.mkdir(parents=True, exist_ok=True)

CN = {
    "expert_low_vol": "Lowanalysis", "risk_parity": "analysis",
    "gate_active": "analysis（analysis）", "expert_reversal": "analysis",
    "gbrt": "analysis", "ridge": "analysis", "equal_weight": "analysis",
    "static_experts": "analysis", "expert_low_turnover": "Lowanalysis",
    "expert_momentum": "analysis", "expert_low_beta": "Low beta analysis",
}


def write_tex(rows: list[str], path: Path, caption: str, label: str, note: str, colspec: str) -> None:
    body = "\n".join(rows)
    tex = (
        "\\begin{table}[htbp]\n\\centering\n"
        f"\\caption{{{caption}}}\n\\label{{{label}}}\n"
        "\\begin{threeparttable}\n\\small\n"
        f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n"
        f"{body}\n\\bottomrule\n\\end{{tabular}}\n"
        "\\begin{tablenotes}[flushleft]\\footnotesize\n"
        f"\\item {note}\n"
        "\\end{tablenotes}\n\\end{threeparttable}\n\\end{table}\n"
    )
    path.write_text(tex, encoding="utf-8")


def table_main() -> None:
    df = pd.read_csv(RESULTS / "exp_ashare_active" / "window_metrics.csv")
    cols = ["cagr", "vol", "sharpe", "sortino", "max_drawdown", "cvar_5", "avg_turnover", "mean_active_exposure"]
    my = df.groupby(["model", "test_year"])[cols].mean().groupby("model").mean().sort_values("sharpe", ascending=False)
    my["cn"] = [CN.get(i, i) for i in my.index]
    my.round(4).to_csv(OUT / "table2_main.csv", encoding="utf-8-sig")

    rows = ["Model & CAGR & analysis & analysis & Sortino & analysis & analysis & analysis \\\\", "\\midrule"]
    for idx, r in my.iterrows():
        name = r["cn"]
        if idx in {"gate_active", "equal_weight"}:
            name = f"\\textbf{{{name}}}"
        sharp = f"\\textbf{{{r['sharpe']:.3f}}}" if idx == "expert_low_vol" else f"{r['sharpe']:.3f}"
        rows.append(
            f"{name} & {r['cagr']:.4f} & {r['vol']:.4f} & {sharp} & {r['sortino']:.3f} & "
            f"${r['max_drawdown']:.3f}$ & {r['avg_turnover']:.3f} & {r['mean_active_exposure']:.3f} \\\\"
        )
    write_tex(rows, OUT / "table2_main.tex",
              "analysis（2014--2025 analysis，analysis）", "tab:main",
              "analysis：analysis $L_1$ analysis。analysis 10 analysis。"
              "analysis Modelanalysis。",
              "lrrrrrrr")
    print("analysis 2 analysis\n", my.round(4).to_string())


def table_significance() -> None:
    df = pd.read_csv(RESULTS / "exp_ashare_active" / "significance_table.csv")
    sh = df[df.metric == "sharpe"].copy()
    sh["diff"] = sh.model.map(lambda m: None)
    sh = sh.sort_values("diff_vs_benchmark", ascending=False)
    sh["cn"] = [CN.get(i, i) for i in sh.model]
    sh.round(4).to_csv(OUT / "table3_significance.csv", index=False, encoding="utf-8-sig")

    rows = ["Model & analysis & 95\\% analysis & 95\\% analysis & analysis & Holm analysis $p$ \\\\", "\\midrule"]
    for _, r in sh.iterrows():
        name = f"\\textbf{{{r['cn']}}}" if r["model"] == "gate_active" else r["cn"]
        lo = f"${r['ci_lo']:+.3f}$" if r["ci_lo"] < 0 else f"$+{r['ci_lo']:.3f}$"
        hi = f"${r['ci_hi']:+.3f}$" if r["ci_hi"] < 0 else f"$+{r['ci_hi']:.3f}$"
        contains = "\\textbf{Yes}" if r["crosses_zero"] else "No"
        rows.append(f"{name} & ${r['diff_vs_benchmark']:+.3f}$ & {lo} & {hi} & {contains} & {r['holm_p']:.3f} \\\\")
    write_tex(rows, OUT / "table3_significance.tex",
              "analysis（analysis：analysis，$n=12$）", "tab:signif",
              "analysis：analysis（analysis 2 analysis，10\\,000 analysis）analysis；$p$ analysis Wilcoxon "
              "analysis Holm analysis。",
              "lrrrrc")
    print("\nanalysis 3 analysis")
    print(sh[["cn", "diff_vs_benchmark", "ci_lo", "ci_hi", "crosses_zero", "holm_p"]].round(4).to_string(index=False))


def table_gamma() -> None:
    rep = json.loads((RESULTS / "hypothesis_main" / "hypothesis_report.json").read_text(encoding="utf-8"))
    e2 = rep["E2_complementarity"]
    df = pd.DataFrame([
        {"analysis": "Mediumanalysis A analysis（$N\\approx438$）", "gamma": e2["gamma"], "theta": e2["theta_95"],
         "months": e2["n_months"], "p": e2["p_value"]},
        {"analysis": "analysis ETF 10 analysis（$N=10$）", "gamma": None, "theta": None, "months": 0, "p": None},
    ])
    df.to_csv(OUT / "table4_gamma.csv", index=False, encoding="utf-8-sig")
    rows = [
        "analysis & $\\hat\\Gamma$ & $\\Theta$（95\\% analysis） & analysis & $p$ analysis \\\\", "\\midrule",
        f"Mediumanalysis A analysis（$N\\approx438$） & ${e2['gamma']:.1e}$ & ${e2['theta_95']:.1e}$ & {e2['n_months']} & {e2['p_value']:.3f} \\\\",
        "analysis ETF 10 analysis（$N=10$） & —— & —— & analysis & —— \\\\",
    ]
    write_tex(rows, OUT / "table4_gamma.tex",
              "analysis—analysis $\\hat\\Gamma$ analysis $\\Theta$", "tab:gamma",
              "analysis：$\\Theta$ analysis（500 analysis，analysis 6 analysis）analysis“analysis”analysis，"
              "analysis $\\hat\\Gamma^*$ analysis 95\\% analysis。analysis 20 analysis。",
              "lrrrr")
    print("\nanalysis 4 analysis：gamma=%.3e theta=%.3e p=%.3f" % (e2["gamma"], e2["theta_95"], e2["p_value"]))


def table_oracle() -> None:
    e3 = pd.read_csv(RESULTS / "hypothesis_main" / "e3_oracle.csv")
    g = e3.groupby("model")[["sharpe", "cagr", "avg_turnover"]].mean()
    names = {"equal_weight": "analysis", "static_experts": "analysis",
             "oracle_gate": "Oracle analysis（analysis）"}
    rep = json.loads((RESULTS / "hypothesis_main" / "hypothesis_report.json").read_text(encoding="utf-8"))
    pl = rep["E5_placebo"]
    g.round(4).to_csv(OUT / "table5_oracle.csv", encoding="utf-8-sig")
    rows = ["analysis & analysis & analysis & analysis \\\\", "\\midrule"]
    for idx in ["equal_weight", "static_experts", "oracle_gate"]:
        if idx not in g.index:
            continue
        r = g.loc[idx]
        rows.append(f"{names[idx]} & {r['sharpe']:.3f} & {r['cagr']*100:.1f}\\% & {r['avg_turnover']:.3f} \\\\")
    rows += [
        "\\midrule",
        "\\multicolumn{4}{l}{\\textit{analysis（analysis—analysis，200 analysis）}} \\\\",
        f"analysis & \\multicolumn{{3}}{{r}}{{${pl['mean_active_placebo']*100:+.3f}\\%$，"
        f"95\\% analysis $[{pl['q05']*100:+.3f}\\%,{pl['q95']*100:+.3f}\\%]$}} \\\\",
    ]
    write_tex(rows, OUT / "table5_oracle.tex",
              "Oracle analysis（analysis）analysis", "tab:oracle",
              "analysis：Oracle analysis，analysis，"
              "analysis，analysis。",
              "lrrr")
    print("\nanalysis 5 analysis\n", g.round(4).to_string())
    print(f"  analysis：{pl['mean_active_placebo']*100:+.4f}%  analysis [{pl['q05']*100:+.4f}%, {pl['q95']*100:+.4f}%]")


def table_states() -> None:
    df = pd.read_csv(RESULTS / "hypothesis_main" / "e4a_state_count.csv")
    g = df.groupby(["n_states", "test_year"])[["sharpe", "mean_active"]].mean().groupby("n_states").mean()
    g.round(4).to_csv(OUT / "table6_states.csv", encoding="utf-8-sig")
    rows = ["analysis $S$ & analysis & analysis \\\\", "\\midrule"]
    for idx, r in g.iterrows():
        sharp = f"\\textbf{{{r['sharpe']:.3f}}}" if r["sharpe"] == g["sharpe"].max() else f"{r['sharpe']:.3f}"
        rows.append(f"{idx} & {sharp} & {r['mean_active']*100:.2f}\\% \\\\")
    write_tex(rows, OUT / "table6_states.tex",
              "analysis（H1）", "tab:states",
              "analysis：analysis 12 analysis，analysis one-hot analysis。"
              "analysis 12 analysis、2 analysis。",
              "lrr")
    print("\nanalysis 6 analysis\n", g.round(4).to_string())


def table_experts() -> None:
    rows = [
        "analysis & analysis & analysis \\\\", "\\midrule",
        "analysis & $0.7\\,\\mathrm{mom}_{12-1}+0.3\\,\\mathrm{mom}_{12}$ & Mediumanalysis \\\\",
        "analysis & $-1.0\\,\\mathrm{mom}_{1}$ & analysis \\\\",
        "Lowanalysis & $-1.0\\,\\mathrm{vol}_{60}$ & Lowanalysis \\\\",
        "Lowanalysis & $0.4\\,\\mathrm{mom}_{12-1}-0.6\\,\\mathrm{turnover}_{20}$ & Lowanalysis \\\\",
        "Low beta & $0.3\\,\\mathrm{mom}_{12-1}-1.0\\,\\beta_{120}$ & analysis \\\\",
    ]
    write_tex(rows, OUT / "table7_experts.tex", "analysis", "tab:expert-def",
              "analysis：analysis 1\\%--99\\% analysis。$\\mathrm{turnover}_{20}$ analysis"
              "（20 analysis 250 analysis），analysis，analysis。",
              "lll")
    (OUT / "table7_experts.csv").write_text(
        "analysis,analysis,analysis\nanalysis,0.7*mom12-1+0.3*mom12,Mediumanalysis\nanalysis,-1.0*mom1,analysis\n"
        "Lowanalysis,-1.0*vol60,Lowanalysis\nLowanalysis,0.4*mom12-1-0.6*turnover20,Lowanalysis\n"
        "Lowbeta,0.3*mom12-1-1.0*beta120,analysis\n", encoding="utf-8-sig")
    print("\nanalysis 7 analysis")


if __name__ == "__main__":
    table_experts()
    table_main()
    table_significance()
    table_gamma()
    table_oracle()
    table_states()
    print("\nanalysis", OUT)
