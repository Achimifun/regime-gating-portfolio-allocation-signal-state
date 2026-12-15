"""Placebo test on the full panel (test year 2020)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
BASE=Path("/Users/yilewang/workspace/10-projects/29-resubmit/analysis")
REPL=Path("/Users/yilewang/workspace/10-projects/29-resubmit/replication")
sys.path.insert(0,str(REPL/"code")); sys.path.insert(0,str(BASE))
import backtest as bt, experiments as ex, panel_data as pdmod
from model import expert_confidence, expert_risk, expert_scores, expert_weights, recent_performance
from model_stable import GateConfig, predict_gate, train_gate

pdmod.DATA=BASE/"data_full_ak"
panel=pdmod.build_panel_data(panel_path=BASE/"data_full_ak/panel_monthly.parquet")
names=[n for n in ex.EXPERT_FEATURES if n in panel.features]
scores=expert_scores({n:panel.features[n] for n in names})
ew=expert_weights(scores,panel.in_universe)
conf=expert_confidence(scores,panel.in_universe).T
vol=panel.features.get("vol60",np.zeros_like(panel.in_universe))
risk=expert_risk(ew,vol).T
windows=ex.make_windows(panel,2014,2025,train_years=5)
w=[x for x in windows if x["test_year"]==2020][0]
tr_lo,tr_hi=w["train"]; te_lo,te_hi=w["test"]

def run_once(ret, seed=7, epochs=80):
    er=np.einsum("ktn,tn->tk",ew,np.nan_to_num(ret))
    perf=recent_performance(er.T)
    cfg=GateConfig(seed=seed,epochs=epochs,objective="active")
    model,_=train_gate(panel.regime[tr_lo:tr_hi],conf[tr_lo:tr_hi],risk[tr_lo:tr_hi],
                       perf[:,tr_lo:tr_hi].T,ew[:,tr_lo:tr_hi],ret[tr_lo:tr_hi],cfg)
    g=predict_gate(model,panel.regime[te_lo:te_hi],conf[te_lo:te_hi],risk[te_lo:te_hi],perf[:,te_lo:te_hi].T)
    ww=np.einsum("tk,ktn->tn",g,ew[:,te_lo:te_hi])
    res=bt.run_backtest(ww,ret[te_lo:te_hi],panel.tradable[te_lo:te_hi],panel.in_universe[te_lo:te_hi],cost_bps=10.0)
    return float(np.nanmean(res.active))

actual=run_once(panel.ret_next,epochs=200)
print("actual",round(actual,5),flush=True)
rng=np.random.default_rng(12345)
T=panel.n_periods; vals=[]
for i in range(100):
    shift=int(rng.integers(1,T))
    perm=np.roll(np.arange(T),shift)
    vals.append(run_once(panel.ret_next[perm]))
vals=np.array(vals)
out={"test_year":2020,"actual_mean_active":actual,"n_perm":len(vals),
     "placebo_mean":float(vals.mean()),"placebo_std":float(vals.std()),
     "q05":float(np.quantile(vals,0.05)),"q95":float(np.quantile(vals,0.95)),
     "p_value":float((vals>=actual).mean())}
(BASE/"results_full"/"placebo_full2020.json").write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
