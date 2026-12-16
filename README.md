# The Value of Regime Gating in Portfolio Allocation

**A Signal–State Complementarity Approach**

Mingyu Fan (corresponding author) and Yile Wang  
School of Economics, Beijing Technology and Business University, Beijing 102488, China

This repository accompanies the [JRFM manuscript](The%20Value%20of%20Regime%20Gating%20in%20Portfolio%20Allocation%20A.pdf). It includes the A-share panel, experiment code, archived results, and figures.

## Overview

The paper examines when a regime-dependent gate adds value by changing the allocation across five portfolio experts: momentum, reversal, low volatility, low turnover, and low beta. The empirical analysis uses Shanghai and Shenzhen A-shares. The panel contains 750,557 stock-month records for 5,203 securities across 262 formation months, from January 2005 through October 2026. The rolling evaluation covers 12 test years and 144 months, from January 2014 through December 2025.

## Archived results

| Measure | Reported value |
| --- | ---: |
| Annualized active return | 6.91% |
| Active information ratio | 1.22 |
| Annual Sharpe difference versus equal weighting | +0.348 |
| 95% confidence interval for the annual Sharpe difference | [0.145, 0.581] |
| Holm-adjusted p-value for the annual comparison | 0.022 |
| Monthly HAC t-statistic for the active return | 4.03 |

The [monthly inference results](replication_revise/results/monthly_inference_full5203.csv) and [annual significance table](replication_revise/results/annual_full5203/significance_table.csv) contain the corresponding estimates.

## Repository structure

| Path | Contents |
| --- | --- |
| [Manuscript PDF](The%20Value%20of%20Regime%20Gating%20in%20Portfolio%20Allocation%20A.pdf) | JRFM submission dated December 15, 2026 |
| [replication_revise/data/](replication_revise/data/) | Monthly panel, market-state series, security metadata, and manifests |
| [replication_revise/code/](replication_revise/code/) | Panel construction, rolling training, backtests, and statistical inference |
| [replication_revise/results/](replication_revise/results/) | Archived monthly returns, window metrics, and statistical results |
| [replication_revise/figures/](replication_revise/figures/) | Experiment figures in PDF and PNG |
| [analysis/](analysis/) | Archived analysis scripts and daily-market-data inputs |

## Checking the archived results

Clone the repository with Git LFS installed and run `git lfs pull` to retrieve the large Parquet files. The primary analysis files are [panel_monthly.parquet](replication_revise/data/panel_monthly.parquet), [monthly_returns_full5203.csv](replication_revise/results/monthly_returns_full5203.csv), and [window_metrics_full5203.csv](replication_revise/results/window_metrics_full5203.csv).

Run the following commands from the repository root to recalculate the annual Sharpe comparison from the archived window metrics. The output goes to a separate directory.

```sh
python -m pip install -r replication_revise/requirements.txt
python replication_revise/code/stat_tests.py --dir replication_revise/results/annual_full5203 --metric sharpe --benchmark equal_weight --out audit-output/annual
```

The [replication notes](replication_revise/README.md) list the original experiment commands. For a fresh training run, follow the working-directory instructions in the replication notes. The supplied market-state series aligns some holding-period returns with their formation months. Reassessing strictly out-of-sample performance requires correcting that timing and rerunning the evaluation.

## Citation

> Fan, M., & Wang, Y. (2026). *The value of regime gating in portfolio allocation: A signal–state complementarity approach* [Manuscript submitted for publication]. School of Economics, Beijing Technology and Business University.

## License

The authors' original replication code is available under the [MIT License](LICENSE). The manuscript, market data, and third-party materials retain their applicable rights and terms.

## Contact

Mingyu Fan — 2401050107@st.btbu.edu.cn  
Yile Wang — 2401050128@st.btbu.edu.cn
