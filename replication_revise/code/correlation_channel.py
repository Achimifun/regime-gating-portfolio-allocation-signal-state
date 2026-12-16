"""Second-order complementarity with the full correlation vector (monthly)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

BASE=Path("/Users/yilewang/workspace/10-projects/29-resubmit/analysis")
REPL=Path("/Users/yilewang/workspace/10-projects/29-resubmit/replication")
sys.path.insert(0,str(REPL/"code")); sys.path.insert(0,str(BASE))
import complementarity as cp, panel_data as pdmod
from model import EXPERT_FEATURES, expert_scores, expert_weights

def stats_by_state(er, states):
    K=er.shape[1]
    uniq=np.unique(states[states>=0])
    pi=np.array([(states==s).mean() for s in uniq])
    vol=np.zeros((len(uniq),K)); corr=np.zeros((len(uniq),K,K))
    for i,s in enumerate(uniq):
        x=er[states==s]
        vol[i]=x.std(axis=0,ddof=1)
        corr[i]=np.corrcoef(x,rowvar=False)
    return pi,vol,corr

def gammas(pi,vol,corr):
    K=vol.shape[1]
    vb=pi@vol; gv=float((pi[:,None]*(vol-vb[None,:])**2).sum()/K)
    gc=0.0
    for k in range(K):
        others=[j for j in range(K) if j!=k]
        cs=corr[:,k,others]; cb=pi@cs
        gc+=float((pi[:,None]*(cs-cb[None,:])**2).sum())
    gc/=K
    return gv,gc

def block_perm(states, block, rng):
    T=len(states); nb=int(np.ceil(T/block))
    starts=rng.integers(0,T,size=nb)
    idx=np.concatenate([(np.arange(s,s+block)%T) for s in starts])[:T]
    return states[idx]

def main():
    pdmod.DATA=BASE/"data_full_ak"
    p=pdmod.build_panel_data(panel_path=BASE/"data_full_ak/panel_monthly.parquet")
    names=[n for n in EXPERT_FEATURES if n in p.features]
    ew=expert_weights(expert_scores({n:p.features[n] for n in names}),p.in_universe)
    er=np.einsum("ktn,tn->tk",ew,np.nan_to_num(p.ret_next))
    idx=p.regime_names.index("mkt_ret_12m")
    for nstates in (3,):
        states=cp.assign_states(p.regime[:,idx],nstates)
        pi,vol,corr=stats_by_state(er,states)
        gv,gc=gammas(pi,vol,corr)
        print("observed gv,gc,total",gv,gc,gv+gc,flush=True)
        out={"observed":{"gamma_vol":gv,"gamma_corr":gc,"gamma_total":gv+gc},"states":nstates,"blocks":{}}
        for block in (3,6,12,24):
            rng=np.random.default_rng(42)
            bv=[];bc=[]
            for _ in range(1000):
                st=block_perm(states,block,rng)
                p2,v2,c2=stats_by_state(er,st)
                a,b=gammas(p2,v2,c2); bv.append(a); bc.append(b)
            bv=np.array(bv); bc=np.array(bc); bt=bv+bc
            out["blocks"][str(block)]={
                "theta95_vol":float(np.quantile(bv,0.95)),"p_vol":float((bv>=gv).mean()),
                "theta95_corr":float(np.quantile(bc,0.95)),"p_corr":float((bc>=gc).mean()),
                "theta95_total":float(np.quantile(bt,0.95)),"p_total":float((bt>=gv+gc).mean())}
            print(block,out["blocks"][str(block)],flush=True)
        (BASE/"results_full"/"correlation_channel_full5203.json").write_text(json.dumps(out,indent=2))
if __name__=="__main__": main()
