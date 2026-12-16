"""Oracle gate upper bound on the full panel (first-order complementarity)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
BASE=Path("/Users/yilewang/workspace/10-projects/29-resubmit/analysis")
REPL=Path("/Users/yilewang/workspace/10-projects/29-resubmit/replication")
sys.path.insert(0,str(REPL/"code")); sys.path.insert(0,str(BASE))
import backtest as bt, complementarity as cp, experiments as ex, panel_data as pdmod
from model import EXPERT_FEATURES, expert_scores, expert_weights

pdmod.DATA=BASE/"data_full_ak"
panel=pdmod.build_panel_data(panel_path=BASE/"data_full_ak/panel_monthly.parquet")
names=[n for n in EXPERT_FEATURES if n in panel.features]
scores=expert_scores({n:panel.features[n] for n in names})
ew=expert_weights(scores,panel.in_universe)
ret=np.nan_to_num(panel.ret_next); uni=panel.in_universe
idx=panel.regime_names.index("mkt_ret_12m"); states=cp.assign_states(panel.regime[:,idx],3)
static=ew.mean(axis=0)
rows=[]
for w in ex.make_windows(panel,2014,2025,train_years=5):
    tr_lo,tr_hi=w["train"]; te_lo,te_hi=w["test"]
    # oracle weights: expert score = expert weight dot conditional mean return by state
    mu_s={}
    for s in np.unique(states[tr_lo:tr_hi]):
        if s<0: continue
        sub=ret[tr_lo:tr_hi][states[tr_lo:tr_hi]==s]
        mu_s[int(s)]=np.nanmean(sub,axis=0)
    fallback=np.nanmean(ret[tr_lo:tr_hi],axis=0)
    mu_all=np.stack([mu_s.get(s,fallback) for s in range(3)])
    w_or=np.zeros_like(uni)
    for t in range(te_lo,te_hi):
        s=int(states[t]) if states[t]>=0 else 0
        sc=ew[:,t,:]@mu_all[s]
        g=np.exp(np.clip(50.0*sc,-30,30)); g=g/max(g.sum(),1e-12)
        w_or[t]=np.einsum("k,kn->n",g,ew[:,t,:])
    for name,ww in [("equal_weight",np.where(uni[te_lo:te_hi]>0,1.0,0.0)),("static_experts",static[te_lo:te_hi]),("oracle_gate",w_or[te_lo:te_hi])]:
        if name=="equal_weight":
            ww=ww/np.maximum(ww.sum(axis=1,keepdims=True),1e-12)
        res=bt.run_backtest(ww,ret[te_lo:te_hi],panel.tradable[te_lo:te_hi],uni[te_lo:te_hi],cost_bps=10.0)
        m=bt.performance(res.net,res.benchmark,res.turnover)
        rows.append({"model":name,"test_year":w["test_year"],**m})
df=pd.DataFrame(rows)
df.to_csv(BASE/"results_full"/"oracle_full.csv",index=False)
print(df.groupby("model")[["cagr","vol","sharpe","sortino","mean_active","sharpe_active","avg_turnover","mean_active_exposure"]].mean().round(4).to_string())
