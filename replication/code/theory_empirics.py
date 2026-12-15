r"""analysis 5--9 analysis：analysis、analysis、analysis。

analysis ``results/theory_main/``：
- ``channel_decomposition.json``  analysis \(\Gamma^{(1)},\Gamma^{(2)}\) analysis
- ``transition.json``             analysis、analysis
- ``optimal_states.json``         analysis \(\hat S^\ast\) analysis
- ``double_sort.json``            analysis
- ``summary.txt``                 analysis
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import complementarity as cp  # noqa: E402
import panel_data as pdmod  # noqa: E402
import theory_core as tc  # noqa: E402
from model import (  # noqa: E402
    EXPERT_FEATURES,
    expert_scores,
    expert_weights,
)

RESULTS = ROOT / "results"


def expert_return_matrix(panel: pdmod.PanelData) -> np.ndarray:
    """(T, K) analysis。"""
    names = [n for n in EXPERT_FEATURES if n in panel.features]
    scores = expert_scores({n: panel.features[n] for n in names})
    ew = expert_weights(scores, panel.in_universe)
    return np.einsum("ktn,tn->tk", ew, np.nan_to_num(panel.ret_next))


def states_for(panel: pdmod.PanelData, n_states: int, var: str = "mkt_ret_12m") -> np.ndarray:
    idx = panel.regime_names.index(var) if var in panel.regime_names else 0
    return cp.assign_states(panel.regime[:, idx], n_states)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--var", default="mkt_ret_12m")
    parser.add_argument("--n-states", type=int, default=3)
    parser.add_argument("--n-boot", type=int, default=500)
    parser.add_argument("--block", type=int, default=6)
    parser.add_argument("--discount", type=float, default=0.98)
    parser.add_argument("--risk-aversion", type=float, default=5.0)
    parser.add_argument("--gate-params", type=int, default=200)
    parser.add_argument("--out", default="theory_main")
    args = parser.parse_args()

    out_dir = RESULTS / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    panel = pdmod.build_panel_data()
    er = expert_return_matrix(panel)
    print(f"panel: T={panel.n_periods} N={panel.n_assets}; expert returns {er.shape}")

    lines: list[str] = []

    # ---------------- analysis 5：analysis ----------------
    states = states_for(panel, args.n_states, args.var)
    stats = tc.RegimeStats.build(states, er)
    dec = tc.channel_decomposition(stats, risk_aversion=args.risk_aversion,
                                  n_boot=args.n_boot, block=args.block)
    (out_dir / "channel_decomposition.json").write_text(
        json.dumps(dec, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    lines.append("=" * 74)
    lines.append("analysis 5：analysis（S=%d，analysis Variable=%s）" % (args.n_states, args.var))
    lines.append("=" * 74)
    lines.append(f"  analysis Observations            : {dec['n_obs_by_state']}")
    lines.append(f"  analysis（analysis）Γ(1)  : {dec['gamma1']:.6e}   analysis Θ(1) = {dec['theta1_95']:.6e}   p = {dec['p1']:.3f}")
    lines.append(f"  analysis（analysis）Γ(2)  : {dec['gamma2']:.6e}   analysis Θ(2) = {dec['theta2_95']:.6e}   p = {dec['p2']:.3f}")
    lines.append(f"  analysis ΔU(1)        : {dec['deltaU1']:.6e}   （λ = {args.risk_aversion}）")
    lines.append(f"  analysis ΔU(2)        : {dec['deltaU2']:.6e}")
    lines.append(f"  analysis YesNoanalysis      : {'Yes' if dec['gamma1'] > dec['theta1_95'] else 'No'}")
    lines.append(f"  analysis YesNoanalysis      : {'Yes' if dec['gamma2'] > dec['theta2_95'] else 'No'}")
    lines.append("")

    # ---------------- analysis 7：analysis ----------------
    P = tc.transition_matrix(states, stats.state_ids)
    pers = tc.persistence_multiplier(P, discount=args.discount)
    pg = tc.persistence_gain(stats, P, discount=args.discount, risk_aversion=args.risk_aversion)
    (out_dir / "transition.json").write_text(
        json.dumps({"P": P.tolist(), **{k: v for k, v in pers.items() if k != "P"},
                    "persistence_gain": pg}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    lines.append("=" * 74)
    lines.append("analysis 7：analysis")
    lines.append("=" * 74)
    lines.append("  analysis P（analysis=analysis，analysis=analysis）：")
    for i, row in enumerate(P):
        lines.append("    " + "  ".join(f"{v:.3f}" for v in row))
    lines.append(f"  analysis（analysis）    : {np.round(pers['diag'], 3).tolist()}")
    lines.append(f"  analysis（analysis）          : {np.round(pers['half_life'], 2).tolist()}")
    lines.append(f"  analysis            : {pers['mean_half_life']:.2f} analysis")
    lines.append(f"  analysis              : {np.round(pers['stationary'], 3).tolist()}")
    lines.append(f"  analysis M_s        : {np.round(pers['multiplier'], 3).tolist()}")
    lines.append(f"  Corr(M_s, Γ(1)_s)     : {pg.get('corr_multiplier_gamma1'):.3f}")
    lines.append(f"  analysis Γ(1)       : {pg.get('weighted_gamma1'):.6e}（analysis {pg.get('unweighted_gamma1'):.6e}）")
    lines.append(f"  analysis              : {pg.get('amplification'):.3f}")
    lines.append("")

    # ---------------- analysis 8：analysis ----------------
    stats_by_S = {S: tc.RegimeStats.build(states_for(panel, S, args.var), er) for S in (2, 3, 4, 5, 6)}
    opt = tc.optimal_states(stats_by_S, n_gate_params=args.gate_params,
                            risk_aversion=args.risk_aversion)
    (out_dir / "optimal_states.json").write_text(
        json.dumps(opt, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    lines.append("=" * 74)
    lines.append("analysis 8：analysis")
    lines.append("=" * 74)
    lines.append("   S    Γ(1)        Θ(1)        analysis      analysis Δ(S)")
    for r in opt["curve"]:
        lines.append(f"  {r['S']}   {r['gamma1']:.3e}  {r['theta1']:.3e}  {r['capacity']:.3e}  {r['delta']:+.3e}")
    lines.append(f"  → analysis Ŝ* = {opt['S_star']}（analysis {args.gate_params} analysis，λ={args.risk_aversion}）")
    lines.append(f"  → analysis   = 3（analysis High）")
    lines.append("")

    # ---------------- analysis（analysis vs analysis） ----------------
    ds = tc.channel_identification_test(stats, n_perm=1000, block=args.block)
    (out_dir / "channel_identification.json").write_text(
        json.dumps(ds, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    lines.append("=" * 74)
    lines.append("analysis：analysis（analysis）vs analysis（analysis）")
    lines.append("=" * 74)
    lines.append(f"  analysis Coefficient CV(1) analysis = {ds['cv1_observed']:.6f}，analysis = {ds['cv1_null_mean']:.6f}，p = {ds['p1']:.3f}")
    lines.append(f"  analysis Coefficient CV(2) analysis = {ds['cv2_observed']:.6f}，analysis = {ds['cv2_null_mean']:.6f}，p = {ds['p2']:.3f}")
    lines.append(f"  analysis = {ds['block']} analysis，analysis = {ds['n_perm']}")
    lines.append("")

    # ---------------- analysis Modelanalysis ----------------
    lines.append("=" * 74)
    lines.append("analysis")
    lines.append("=" * 74)
    verdict1 = "No" if dec["gamma1"] <= dec["theta1_95"] else "Yes"
    verdict2 = "Yes" if dec["gamma2"] > dec["theta2_95"] else "No"
    lines.append(f"  analysis 2（analysis）：Γ(1) analysis Θ(1)？            {verdict1}")
    lines.append(f"  analysis 4（analysis）：Γ(2) analysis Θ(2)（analysis）？ {verdict2}")
    lines.append(f"  analysis 7（analysis）：analysis {pers['mean_half_life']:.2f} analysis，analysis {pg.get('amplification'):.2f}")
    lines.append(f"  analysis 8（analysis）：Ŝ* = {opt['S_star']}，analysis = 3")
    lines.append("")

    text = "\n".join(lines)
    (out_dir / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
