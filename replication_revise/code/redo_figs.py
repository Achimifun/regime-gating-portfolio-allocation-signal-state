from __future__ import annotations
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[2] / "analysis"
OUT=Path(__file__).resolve().parents[2] / "replication_revise" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "font.family":"serif","font.serif":["Times New Roman"],"font.weight":"bold",
    "axes.labelweight":"bold","axes.titleweight":"bold","font.size":12,
    "axes.labelsize":13,"xtick.labelsize":11,"ytick.labelsize":11,"legend.fontsize":10,
    "axes.linewidth":1.2,"axes.edgecolor":"black","xtick.direction":"in","ytick.direction":"in",
    "xtick.major.width":1.1,"ytick.major.width":1.1,"pdf.fonttype":42,"ps.fonttype":42,
    "figure.facecolor":"white","axes.facecolor":"white"})
NAVY="#1f3b73"; TEAL="#2a9d8f"; ORANGE="#e76f51"; GREY="#6c757d"; LIGHT="#d9d9d9"

def style(ax):
    for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(1.2)
    ax.grid(True,linestyle=":",linewidth=0.6,color="#c8c8c8",alpha=0.9); ax.set_axisbelow(True)

def save(fig,name):
    fig.savefig(OUT/f"{name}.pdf",bbox_inches="tight")
    fig.savefig(OUT/f"{name}.png",dpi=300,bbox_inches="tight"); plt.close(fig)

# Fig 3
idx=pd.read_parquet(BASE/"data_full_ak"/"index_daily.parquet")
idx["date"]=pd.to_datetime(idx["ym"].astype(str)+"-01"); idx=idx.sort_values("date")
w=pd.read_csv(BASE/"results_full"/"window_metrics_full5203.csv")
gt=w[w.model=="gate_active"].groupby("test_year")["sharpe"].mean(); ew=w[w.model=="equal_weight"].groupby("test_year")["sharpe"].mean()
diff=(gt-ew).loc[2014:2025]
env=idx.set_index("date").copy(); env["year"]=env.index.year
ann=env.groupby("year").agg(vol=("mkt_ret",lambda x:x.std()*np.sqrt(12)))
df=pd.DataFrame({"diff":diff}).join(ann,how="inner").loc[2014:2025]
fig,ax=plt.subplots(figsize=(6.8,5.0))
ax.scatter(df["vol"],df["diff"],s=52,color=NAVY,edgecolor="white",linewidth=0.8,zorder=3)
offs={2014:(-34,6),2015:(-36,4),2016:(8,4),2017:(7,-12),2018:(-36,-12),2019:(5,4),
      2020:(5,4),2021:(-18,-18),2022:(5,4),2023:(5,4),2024:(5,4),2025:(5,4)}
for yr,row in df.iterrows():
    ax.annotate(str(yr),(row["vol"],row["diff"]),xytext=offs.get(yr,(5,4)),textcoords="offset points",fontsize=10,fontweight="bold",color="#333333")
ax.axhline(0,color="black",lw=0.9)
q=pd.qcut(df["vol"],3,labels=False); means=df.groupby(q).mean(numeric_only=True)
ax.plot(means["vol"],means["diff"],color=ORANGE,lw=1.8,marker="s",markersize=6,markerfacecolor="white",markeredgewidth=1.5,zorder=2)
ax.set_xlabel("Annual market volatility (annualized)"); ax.set_ylabel("Gated minus equal-weight Sharpe difference")
style(ax)
ax.text(0.56,0.94,r"Spearman $\rho=-0.259$ ($p=0.417$)",transform=ax.transAxes,fontsize=11,fontweight="bold",va="top")
save(fig,"fig3_vol_vs_diff")

# Fig 5
bps=np.array([0,5,10,20,30,50]); gd=np.array([0.361,0.354,0.348,0.334,0.320,0.293])
ss=pd.read_csv(BASE/"results_full"/"states_3seeds_full.csv").groupby("S")[["sharpe","mean_active"]].mean()
tt=pd.read_csv(BASE/"results_full"/"train_3seeds_full.csv").groupby("train_years")["sharpe"].mean()
fig=plt.figure(figsize=(9.2,5.4))
gs=fig.add_gridspec(2,2,height_ratios=[1,1],hspace=0.45,wspace=0.32)
ax=fig.add_subplot(gs[0,:])
ax.plot(bps,gd,"o-",color=NAVY,lw=1.6,markersize=6,markerfacecolor="white",markeredgewidth=1.4)
coef=np.polyfit(bps,gd,1); xs=np.linspace(0,60,100); ax.plot(xs,np.polyval(coef,xs),ls="--",color=GREY,lw=1.3); ax.axhline(0,color="black",lw=0.8)
ax.set_xlim(-2,55); ax.set_ylim(0.25,0.38)
ax.set_xlabel("One-way transaction cost (bp)"); ax.set_ylabel("Sharpe difference vs EW")
style(ax); ax.text(0.01,1.05,"(a)",transform=ax.transAxes,fontsize=14,fontweight="bold")
ax=fig.add_subplot(gs[1,0])
ax.bar([str(s) for s in ss.index],ss["mean_active"]*100,color=[LIGHT,NAVY,"#9fb3d1"],edgecolor="black",linewidth=0.8,zorder=3)
for i,(s,row) in enumerate(ss.iterrows()):
    ax.text(i,row["mean_active"]*100+0.15,f"{row['mean_active']*100:.2f}%",ha="center",va="bottom",fontsize=11,fontweight="bold")
ax.set_xlabel("Number of regimes, S"); ax.set_ylabel("Mean active return (%)"); ax.set_ylim(0,8)
style(ax); ax.text(0.01,1.05,"(b)",transform=ax.transAxes,fontsize=14,fontweight="bold")
ax=fig.add_subplot(gs[1,1])
ax.bar([str(t) for t in tt.index],tt.values,color=[LIGHT,NAVY,"#9fb3d1"],edgecolor="black",linewidth=0.8,zorder=3)
for i,(t,v) in enumerate(tt.items()):
    ax.text(i,v+0.01,f"{v:.3f}",ha="center",va="bottom",fontsize=11,fontweight="bold")
ax.axhline(0.523,color=GREY,ls=":",lw=1.1); ax.set_xlabel("Training-window length (years)"); ax.set_ylabel("Gated Sharpe ratio"); ax.set_ylim(0.6,0.95)
style(ax); ax.text(0.01,1.05,"(c)",transform=ax.transAxes,fontsize=14,fontweight="bold")
save(fig,"fig5_marginal_effects")

# Fig 6
blocks=[3,6,12,24]; p1=[0.010,0.032,0.042,0.038]; p2=[0.408,0.420,0.464,0.492]; p3=[0.149,0.178,0.300,0.322]
fig=plt.figure(figsize=(9.2,5.6))
gs=fig.add_gridspec(2,2,height_ratios=[1,1],hspace=0.45,wspace=0.3)
ax=fig.add_subplot(gs[0,:])
ax.plot(blocks,p1,"o-",color=NAVY,lw=1.5,markersize=6,label="First order")
ax.plot(blocks,p2,"s--",color=GREY,lw=1.3,markersize=5.5,label="Second order (vol)")
ax.plot(blocks,p3,"d:",color=ORANGE,lw=1.3,markersize=5.5,label="Second order (vol+corr)")
ax.axhline(0.05,color="black",ls=":",lw=1.0); ax.set_xlabel("Block-bootstrap length (months)"); ax.set_ylabel("Threshold-test $p$-value")
ax.set_xticks(blocks); ax.set_ylim(0,0.55); ax.legend(loc="upper center", bbox_to_anchor=(0.5,1.28), ncol=3, frameon=False, fontsize=10)
style(ax); ax.text(0.01,1.05,"(a)",transform=ax.transAxes,fontsize=14,fontweight="bold")
ax=fig.add_subplot(gs[1,0])
r=pd.read_csv(BASE/"results_full"/"regimedef_full.csv"); r["diff"]=r["sharpe"]-0.523
rr=r.groupby(["variable","S"])["diff"].mean().reset_index()
labels={"mkt_ret_12m":"12M return","mkt_vol_6m":"6M volatility","mkt_drawdown_1y":"1Y drawdown","cs_disp":"CS dispersion"}
rr["lab"]=rr["variable"].map(labels)+" (S="+rr["S"].astype(str)+")"; rr=rr.sort_values("diff")
ax.barh(range(len(rr)),rr["diff"],color=NAVY,edgecolor="black",linewidth=0.6,zorder=3)
ax.set_yticks(range(len(rr))); ax.set_yticklabels(rr["lab"],fontsize=9.5)
ax.axvline(0.348,color=ORANGE,ls=":",lw=1.2); ax.set_xlabel("Sharpe difference vs EW")
style(ax); ax.text(0.01,1.05,"(b)",transform=ax.transAxes,fontsize=14,fontweight="bold")
ax=fig.add_subplot(gs[1,1])
subs=["2014–2019","2020–2025"]; vals=[0.504,0.192]
ax.bar(subs,vals,color=[NAVY,"#9fb3d1"],edgecolor="black",linewidth=0.8,zorder=3,width=0.55)
for i,v in enumerate(vals): ax.text(i,v+0.015,f"{v:.3f}",ha="center",va="bottom",fontsize=12,fontweight="bold")
ax.set_ylabel("Sharpe difference vs EW"); ax.set_ylim(0,0.6)
style(ax); ax.text(0.01,1.05,"(c)",transform=ax.transAxes,fontsize=14,fontweight="bold")
save(fig,"fig6_robustness")
print("redone")
