# U.S. County Minimum-Wage Empirical Application (`mpdta`)

This directory contains the benchmark minimum-wage panel dataset and all final empirical outputs reported in **Section 6 (Figure 5)** and **Supplementary Section S6.8 (Tables S16–S18)** of the manuscript.

- **`mpdta.csv`**: Balanced panel of 500 U.S. counties observed annually from 2003 to 2007 (2,500 county-year observations; variables `year`, `countyreal`, `lpop`, `lemp`, `first.treat`, `treat`), originally analyzed by Callaway and Sant'Anna (2021) and available in the `did` R package.
- **[`results/`](results/)**: Validated estimates, county-year CATT summaries (`application_catt_rep*.csv`), population-tercile GATEs (`application_gates_rep*.csv`), pairwise tercile contrasts (`application_contrasts_rep*.csv`), prior-rate sensitivity, pre-trend slope/lead diagnostics (`application_pretrend_diagnostics.csv`), provenance, and Figure 5 ([`fig_mpdta_gate_kde.pdf`](results/fig_mpdta_gate_kde.pdf)).
- **[`tables/`](tables/)**: Ready-to-compile LaTeX fragments matching Supplementary Tables S16–S18 ([`tab_application_estimates.tex`](tables/tab_application_estimates.tex), [`tab_application_prior_sensitivity.tex`](tables/tab_application_prior_sensitivity.tex), [`tab_application_pretrend.tex`](tables/tab_application_pretrend.tex)).

## Headline findings & reproducibility

- **Primary specification** (`spec="structured_rfx_unit"`, `sigma2_rate=1`, seed bundle `rep=0`, 291 treated county-year observations across 191 counties): overall ATT of **$-4.72\%$** (95% credible interval $[-7.33\%, -2.03\%]$, $p_{\mathrm{Bayes}} = 0.001$). Omitting unit random intercepts (`spec="structured"`) yields $-4.66\%$ ($[-7.98\%, -1.38\%]$).
- **Sensitivity & pre-trends**: Across three independent seed bundles and $\beta_\sigma \in \{0.1, 1.0, 10.0\}$, estimates remain tightly clustered between $-4.65\%$ and $-4.89\%$ under unit random intercepts. Pre-treatment lead diagnostics do not reject conditional parallel trends (slope $-0.0057$, 95% CI $[-0.0202, 0.0071]$, $p_{\mathrm{tail}} = 0.206$).
- **Campaign source & integration script**: All 27 application jobs (9 base-prior + 18 sensitivity runs) were executed and validated in [`../simulation_studies/didbcf_campaigns/pretrend_sensitivity_and_application/`](../simulation_studies/didbcf_campaigns/pretrend_sensitivity_and_application/) and integrated via [`integrate_application.py`](../simulation_studies/didbcf_campaigns/pretrend_sensitivity_and_application/analysis/integrate_application.py). See [`../RESULTS_GUIDE.md`](../RESULTS_GUIDE.md#application-files-and-filters) for filtering rules.

## Earlier empirical work

Initial unrestricted `mu(D, t, X)` notebooks, MCMC seed-instability diagnostics (`ATT_SEED_INSTABILITY.md`), and pre-repair September 2026 structured fits are preserved for transparency in [`../Old_Simulation_Studies/Empirical_Study/`](../Old_Simulation_Studies/Empirical_Study/).
