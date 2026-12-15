r"""analysis—analysis $\hat\Gamma$ analysis $\Theta$ analysis。

analysis
--------
analysis 2 analysis $\hat\Gamma>\Theta+2\lambda\kappa C(\hat g)$。
analysis (4.2) analysis $\hat\Gamma$ analysis (4.3) analysis $\Theta$ analysis，
analysis**analysis**analysis $\hat\Gamma$ analysis"analysis"analysis，
analysis。

analysis
--------
1. analysis $t$ analysis，analysis：

   $$r_{i,t+1}=a_t+\sum_j c_{j,t}\,\tilde x_{j,i,t}+\varepsilon_{i,t+1}$$

   analysis Coefficientanalysis $c_t$。

2. analysis $s$ analysis：$\hat b_{j,s}=\frac{1}{|T_s|}\sum_{t\in T_s}c_{j,t}$。

3. analysis
   $$\hat\Gamma=\frac1J\sum_j\sum_s\hat\pi_s\big(\hat b_{j,s}-\hat{\bar b}_j\big)^2 .$$

4. analysis $H_0$：$c_t$ analysis（analysis）。analysis $L$ analysis
   analysis，analysis $\hat\Gamma^{*(b)}$；
   $\Theta$ analysis $\hat\Gamma^{*}$ analysis 95% analysis（analysis）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ComplementarityResult:
    gamma: float
    theta_95: float
    theta_mean: float
    ic_by_state: dict
    ic_overall: dict
    p_value: float
    n_months: int
    state_counts: dict
    feature_names: list[str] = field(default_factory=list)
    bootstrap: np.ndarray = field(default_factory=lambda: np.array([]))
    identified: bool = True
    note: str = ""

    @property
    def exceeds_threshold(self) -> bool:
        if not self.identified or not np.isfinite(self.gamma) or not np.isfinite(self.theta_95):
            return False
        return self.gamma > self.theta_95

    def summary(self) -> dict:
        return {
            "identified": bool(self.identified),
            "note": self.note,
            "gamma": None if not np.isfinite(self.gamma) else self.gamma,
            "theta_95": None if not np.isfinite(self.theta_95) else self.theta_95,
            "theta_mean": None if not np.isfinite(self.theta_mean) else self.theta_mean,
            "gamma_minus_theta": (None if not (np.isfinite(self.gamma) and np.isfinite(self.theta_95))
                                  else self.gamma - self.theta_95),
            "exceeds": bool(self.exceeds_threshold),
            "p_value": None if not np.isfinite(self.p_value) else self.p_value,
            "n_months": self.n_months,
            "state_counts": self.state_counts,
            "ic_overall": self.ic_overall,
        }


def cross_sectional_ic(
    features: np.ndarray,
    forward_returns: np.ndarray,
    universe: np.ndarray,
    *,
    min_assets: int = 20,
) -> np.ndarray:
    """analysis，analysis (T, J) analysis Coefficient。

    analysis
    ----
    features : (T, N, J) analysis
    forward_returns : (T, N) analysis
    universe : (T, N) 1=analysis
    min_assets : analysis。analysis IC analysis，
        analysis。analysis（analysis 10 analysis ETF）analysis**analysis**analysis，
        analysis Yesanalysis 2 analysis H2 analysis。
    """
    T, N, J = features.shape
    out = np.full((T, J), np.nan)
    for t in range(T):
        mask = (universe[t] > 0) & np.isfinite(forward_returns[t])
        if mask.sum() < min_assets:
            continue
        X = features[t][mask]
        y = forward_returns[t][mask]
        keep = np.isfinite(X).all(axis=1) & np.isfinite(y)
        if keep.sum() < min_assets:
            continue
        Xk, yk = X[keep], y[keep]
        # analysis（analysis）
        Xc = Xk - Xk.mean(axis=0, keepdims=True)
        yc = yk - yk.mean()
        try:
            coef, *_ = np.linalg.lstsq(Xc, yc, rcond=None)
        except np.linalg.LinAlgError:
            continue
        out[t] = coef
    return out


def assign_states(regime_var: np.ndarray, n_states: int, *, labels: np.ndarray | None = None) -> np.ndarray:
    """analysis Variableanalysis；NaN analysis。"""
    x = np.asarray(regime_var, dtype=float)
    states = np.full(x.shape, -1, dtype=int)
    valid = np.isfinite(x)
    if labels is not None:
        states[valid] = labels[valid]
        return states
    if valid.sum() < n_states * 3:
        states[valid] = 0
        return states
    qs = np.quantile(x[valid], np.linspace(0, 1, n_states + 1)[1:-1])
    states[valid] = np.searchsorted(qs, x[valid], side="right")
    return states


def _gamma_from_ic(ic: np.ndarray, states: np.ndarray) -> float:
    r"""analysis IC analysis $\hat\Gamma$。"""
    valid = np.isfinite(ic).all(axis=1) & (states >= 0)
    if valid.sum() < 10:
        return np.nan
    ic_v, st_v = ic[valid], states[valid]
    uniq = np.unique(st_v)
    if uniq.size < 2:
        return np.nan
    pi = np.array([(st_v == s).mean() for s in uniq])
    b = np.stack([ic_v[st_v == s].mean(axis=0) for s in uniq])       # (S, J)
    bbar = pi @ b                                                     # (J,)
    gamma = float((pi[:, None] * (b - bbar[None, :]) ** 2).sum() / b.shape[1])
    return gamma


def block_bootstrap_gamma(
    ic: np.ndarray,
    states: np.ndarray,
    *,
    n_boot: int = 500,
    block: int = 6,
    seed: int = 42,
) -> np.ndarray:
    r"""analysis $\hat\Gamma$ analysis（analysis：analysis）。

    analysis"analysis"analysis，analysis IC analysis；analysis
    analysis $\hat\Gamma$。analysis
    $\hat\Gamma$，analysis Highanalysis $\Theta$。
    """
    valid = np.isfinite(ic).all(axis=1)
    ic_v, st_v = ic[valid], states[valid]
    T = ic_v.shape[0]
    if T < 2 * block:
        return np.array([])
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(T / block))
    out = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, T, size=n_blocks)
        idx = np.concatenate([(np.arange(s, s + block) % T) for s in starts])[:T]
        out[b] = _gamma_from_ic(ic_v[idx], st_v[idx])
    return out[np.isfinite(out)]


def estimate_complementarity(
    features: np.ndarray,
    forward_returns: np.ndarray,
    universe: np.ndarray,
    states: np.ndarray,
    *,
    feature_names: list[str] | None = None,
    n_boot: int = 500,
    block: int = 6,
    seed: int = 42,
    min_assets: int = 20,
    min_months: int = 12,
) -> ComplementarityResult:
    r"""analysis：analysis IC，analysis $\hat\Gamma$ analysis $\Theta$。

    analysis（analysis IC analysis）analysis，analysis ``identified=False``
    analysis NaN。analysis**analysis Mediumanalysis**，analysis 2 analysis H2，
    analysis。
    """
    ic = cross_sectional_ic(features, forward_returns, universe, min_assets=min_assets)
    valid = np.isfinite(ic).all(axis=1) & (states >= 0)
    n_valid = int(valid.sum())

    if n_valid < min_months:
        return ComplementarityResult(
            gamma=np.nan, theta_95=np.nan, theta_mean=np.nan,
            ic_by_state={}, ic_overall=[], p_value=np.nan,
            n_months=n_valid, state_counts={}, feature_names=feature_names or [],
            bootstrap=np.array([]), identified=False,
            note=f"analysis {n_valid} < {min_months}：analysis，analysis",
        )

    ic_v, st_v = ic[valid], states[valid]
    uniq = np.unique(st_v)
    ic_by_state = {int(s): ic_v[st_v == s].mean(axis=0).tolist() for s in uniq}
    ic_overall = ic_v.mean(axis=0).tolist()

    gamma = _gamma_from_ic(ic_v, st_v)
    if not np.isfinite(gamma) or uniq.size < 2:
        return ComplementarityResult(
            gamma=np.nan, theta_95=np.nan, theta_mean=np.nan,
            ic_by_state=ic_by_state, ic_overall=ic_overall, p_value=np.nan,
            n_months=n_valid, state_counts={int(s): int((st_v == s).sum()) for s in uniq},
            feature_names=feature_names or [], bootstrap=np.array([]), identified=False,
            note=f"analysis {uniq.size} < 2，analysis",
        )

    boot = block_bootstrap_gamma(ic_v, st_v, n_boot=n_boot, block=block, seed=seed)
    theta_95 = float(np.quantile(boot, 0.95)) if boot.size else np.nan
    theta_mean = float(boot.mean()) if boot.size else np.nan
    p_value = float((boot >= gamma).mean()) if boot.size else np.nan

    return ComplementarityResult(
        gamma=float(gamma),
        theta_95=theta_95,
        theta_mean=theta_mean,
        ic_by_state=ic_by_state,
        ic_overall=ic_overall,
        p_value=p_value,
        n_months=n_valid,
        state_counts={int(s): int((st_v == s).sum()) for s in uniq},
        feature_names=feature_names or [],
        bootstrap=boot,
    )


def state_conditional_sharpe(
    strategy_returns: np.ndarray,
    states: np.ndarray,
    *,
    periods_per_year: int = 12,
) -> dict:
    """analysis，analysis"analysis"。"""
    out = {}
    for s in np.unique(states[states >= 0]):
        x = strategy_returns[(states == s) & np.isfinite(strategy_returns)]
        if x.size < 6 or x.std(ddof=1) == 0:
            out[int(s)] = {"n": int(x.size), "sharpe": np.nan, "mean": float(x.mean()) if x.size else np.nan}
            continue
        out[int(s)] = {
            "n": int(x.size),
            "sharpe": float(x.mean() / x.std(ddof=1) * np.sqrt(periods_per_year)),
            "mean": float(x.mean()),
        }
    return out
