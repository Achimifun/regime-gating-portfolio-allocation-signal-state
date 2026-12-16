"""Number-of-regimes sensitivity with three seeds on the full panel."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
BASE=Path("/Users/yilewang/workspace/10-projects/29-resubmit/analysis")
REPL=Path("/Users/yilewang/workspace/10-projects/29-resubmit/replication")
sys.path.insert(0,str(REPL/"code")); sys.path.insert(0,str(BASE))
import backtest as bt, complementarity as cp, experiments as ex, panel_data as pdmod
from model_stable import (GateConfig, expert_confidence, expert_risk, expert_scores,
                          expert_weights, predict_gate, recent_performance, train_gate)

pdmod.DATA=BASE/"data_full_ak"
panel=pdmod.build_panel_data(panel_path=BASE/"data_full_ak/panel_monthly.parquet")
names=[n for n in ex.EXPERT_FEATURES if n in panel.features]
scores=expert_scores({n:panel.features[n] for n in names})
ew=expert_weights(scores,panel.in_universe)
conf=expert_confidence(scores,panel.in_universe).T
risk=expert_risk(ew,panel.features.get("vol60",np.zeros_like(panel.in_universe))).T
er=np.einsum("ktn,tn->tk",ew,np.nan_to_num(panel.ret_next))
perf=recent_performance(er.T)
idx=panel.regime_names.index("mkt_ret_12m")
rows=[]
for S in (2,3,4):
    states=cp.assign_states(panel.regime[:,idx],S)
    onehot=np.eye(S)[np.clip(states,0,S-1)]
    reg=np.concatenate([panel.regime,onehot],axis=1)
    for w in ex.make_windows(panel,2014,2025,train_years=5):
        tr_lo,tr_hi=w["train"]; va_lo,va_hi=w["valid"]; te_lo,te_hi=w["test"]
        for seed in (7,19,42):
            best=None
            for rp,tp in ((0.1,0.05),(0.3,0.2),(0.6,0.4)):
                cfg=GateConfig(seed=seed,risk_penalty=rp,turnover_penalty=tp,entropy_penalty=0.01,epochs=200,objective="active")
                model,_=train_gate(reg[tr_lo:tr_hi],conf[tr_lo:tr_hi],risk[tr_lo:tr_hi],perf[:,tr_lo:tr_hi].T,
                                   ew[:,tr_lo:tr_hi],panel.ret_next[tr_lo:tr_hi],cfg)
                gva=predict_gate(model,reg[va_lo:va_hi],conf[va_lo:va_hi],risk[va_lo:va_hi],perf[:,va_lo:va_hi].T)
                wva=np.einsum("tk,ktn->tn",gva,ew[:,va_lo:va_hi])
                rv=bt.run_backtest(wva,panel.ret_next[va_lo:va_hi],panel.tradable[va_lo:va_hi],panel.in_universe[va_lo:va_hi],cost_bps=10.0)
                sc=bt.sharpe_from_series(rv.net)
                if best is None or (np.isfinite(sc) and sc>best[0]): best=(sc,model)
            g=predict_gate(best[1],reg,conf,risk,perf.T)
            ww=np.einsum("tk,ktn->tn",g,ew)
            res=bt.run_backtest(ww[te_lo:te_hi],panel.ret_next[te_lo:te_hi],panel.tradable[te_lo:te_hi],
                                panel.in_universe[te_lo:te_hi],cost_bps=10.0)
            m=bt.performance(res.net,res.benchmark,res.turnover)
            rows.append({"S":S,"seed":seed,"test_year":w["test_year"],**m})
df=pd.DataFrame(rows); df.to_csv(BASE/"results_full"/"states_3seeds_full.csv",index=False)
print(df.groupby("S")[["sharpe","mean_active","avg_turnover"]].mean().round(4).to_string())
