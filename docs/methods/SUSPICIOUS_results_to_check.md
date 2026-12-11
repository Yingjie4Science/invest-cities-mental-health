# Suspicious results to double-check

> Files moved on 2026-12-11: the tables named below are now in `results/tables/2026-07_june-run/`; figures are in `results/figures/`.

Log of anomalies found while comparing the three greening scenarios (Cost_NDVI_TCCAdjusted_Monotonic_V1, `_a` files) and during the equity / prevalence work. None are necessarily errors, but each should be confirmed before the narrative is locked. Scenario totals are over the 76 study cities / 14,396 tracts.

---

## 1. Preventable cases are essentially flat across +10 / +30 / +50 % (highest priority)

| Target | Preventable cases | Health savings | Cost | Mean ΔTCC (pp) | Mean ΔNDVI |
|--------|-------------------|----------------|------|----------------|------------|
| +10%   | 301,258           | $3.31B         | $3.57B  | 0.74 | 0.0044 |
| +30%   | 300,329           | $3.30B         | $9.81B  | 1.91 | 0.0110 |
| +50%   | 301,261           | $3.31B         | $15.23B | 2.76 | 0.0157 |

Canopy actually added (ΔTCC) rises ~3.7× and ΔNDVI ~3.6×, yet preventable cases and health savings barely move (<0.4%). **Confirm this is a genuine saturating dose–response (NDVI→mental-health response flattening) and not a cap/clip in the pipeline.** This is the linchpin of the proposed "diminishing returns" section, so the mechanism needs a clean one-paragraph explanation in Methods.

## 2. ~99% of tracts show no change from +10% to +50%

Of 14,396 tracts, **14,260 (99.0%)** change by ≤0.01 preventable cases between +10% and +50%; only 89 increase and 99 decrease. Tract-level correlation of pd_cases(+10%) vs pd_cases(+50%) = 0.978. Consistent with #1 but unusually stark — worth confirming the +30/+50 runs actually re-computed health outcomes rather than re-using the +10% values for most tracts.

## 3. Some tracts LOSE preventable cases at higher canopy — dropping to exactly 0

97 tracts have lower preventable cases at +50% than +10% (net −2,607). Notably, the largest drops go to **exactly 0.0** (from 50–65 cases), and are concentrated in Texas cities. Preventable benefit going to zero when *more* canopy is added is not physically plausible and looks like a dropout/NA-to-0 or capping issue.

| GEOID (tract) | City GEOID | pd_cases +10% | pd_cases +50% | change |
|---|---|---|---|---|
| 48439111530 | 4804000 | 65.6 | 0.0 | −65.6 |
| 48029181826 | 4865000 | 65.1 | 0.0 | −65.1 |
| 48201231900 | 4835000 | 64.8 | 0.0 | −64.8 |
| 48453036700 | 4805000 | 52.4 | 0.0 | −52.4 |
| 48085031709 | 4819000 | 52.0 | 0.0 | −52.0 |

(Full list in `outputs/tract_pd_10v50.csv`.) **Check why these tracts return 0 at +50%** — likely a join/merge dropout or a divide-by-zero → 0 in the PD calculation at the higher target.

## 3b. ~18% of tracts have zero preventable cases — split into legitimate vs anomalous

Of 14,396 tracts, 2,548 (17.7%) have `pd_cases = 0` at +10% (2,480 are zero in all three scenarios). This decomposes into two very different groups:

- **Group A — structural zeros: 2,032 tracts (14.1%).** No canopy could be added (`actual_delta_tcc ≈ 0`, `total_cost_usd ≈ 0`; 67% are land-constrained). Zero benefit is *correct* here — the intervention physically cannot happen (no plantable land). Just describe this in Methods; not a bug.
- **Group B — anomalous: 516 tracts (3.6%).** Canopy **was** added (median +0.64 pp, positive ΔNDVI) and money **was** spent (**$255 million total**), yet `pd_cases = 0`. 509 of 516 stay zero even at +50%. This is internally inconsistent: raising NDVI but modelling zero health benefit.

**CONFIRMED — it is a whole-city failure in 4 Florida cities, not scattered tracts.** Diagnosis (see `outputs/city_zero_benefit_rate.csv`):

| City | Tracts | % zero-benefit | Preventable cases | Modeled cost |
|------|--------|----------------|-------------------|--------------|
| Orlando, FL | 81 | **100%** | 0 | $72.4M |
| Fort Lauderdale, FL | 54 | **100%** | 0 | $10.3M |
| Miami, FL | 130 | **100%** | 0 | $9.6M |
| Hialeah, FL | 61 | **100%** | 0 | $2.1M |

These four cities produce **exactly zero preventable cases across every one of their tracts** while incurring **$94.4M** in modeled greening cost — internally impossible. Key point: the source prevalence layer **does contain** Miami-Dade data (518 tracts in `prevalence_rate_usa_2021.shp`), so the baseline data exists but **was not applied to these cities** in the PD pipeline. This is a per-city input/join failure (likely a tract-GEOID vintage mismatch or a missing per-city risk input in the model run), **not** missing source data and **not** a real dose–response result.

**Verification (robust merge):** all tracts in these four cities have **NA depression prevalence** in `prevalence_rate_usa_2021.shp` — Orlando 0/81, Fort Lauderdale 0/54, Miami 0/130, Hialeah 0/61 with a valid (>0) prevalence value. Control cities are fine (New York 1,902/2,216; Houston 362/850). So the source layer does not contain usable baseline prevalence for these four cities (tract-GEOID vintage mismatch), and preventable cases are genuinely undefined there — not zero.

**RESOLUTION (applied):** the four cities are treated as data-unavailable and **excluded from the analysis and all result summaries → n = 72 study cities**. Updated: `scenario_summary_Table1.xlsx` / `scenario_summary_publication.csv`, both scenario figures, and `code/13-scenario-comparison.Rmd` (adds an `excl_cities` filter). Canonical lists: `excluded_cities.csv` (n = 4) and `study_cities_n72.csv` (n = 72). Effect on totals: preventable cases unchanged (excluded cities were 0), cost falls ~$94M at +10%, ROI 0.93 → 0.95. **Still to do by the modelling team:** ideally re-run the PD model for these cities with a corrected prevalence join (matching tract vintages) so they can be reinstated; the equity (SVI) and earlier city-level analyses should also be regenerated at n = 72 for full consistency. Supporting data: `zero_benefit_greened_tracts.csv`, `city_zero_benefit_rate.csv`.

## 4. Marginal benefit is negative for +10→+30%

Going +10%→+30% adds **$6.24B** in cost but −929 preventable cases (benefit slightly *decreases*); +30%→+50% adds $5.42B for +932. Within noise of zero, but the negative increment is odd and tied to #3.

## 5. Aggregate ROI vs tract-level median ROI look inconsistent (definition, not bug)

- Aggregate ROI at +10% (Σsavings / Σcost) = **0.93** (below break-even).
- Earlier equity analysis reported tract-level **median** ROI ≈ 1.0 at +10% and up to ~4.2 in the most-vulnerable quartile.

These are not contradictory — the aggregate is cost-weighted (dominated by expensive, low-return tracts) while the median is the middle tract — but the paper must state which is used where, or a reviewer will read it as a discrepancy. Recommend reporting both explicitly.

## 6. Data-coverage gaps carried from earlier steps

- **Depression-prevalence map:** only **71 of 76** study cities resolve in the tract→place prevalence + density join (5 missing). Recoverable via the model's own tract→city mapping.
- **SVI equity merge:** 234 of 14,396 result tracts (1.6%) had no SVI 2022 match and were dropped.
- **ROI interaction model:** fit on 9,785 of ~14,400 tracts (only those with positive cost, ROI and baseline canopy — log transform).
- **Atlanta** had missing `POP2021_le` (place population); coalesced with `POP2021` in the city-level work.

## 7. Duplicate `_a` / `_b` runs

Each scenario has `_a` and `_b` result files with near-identical city totals (tract pd_cases correlation ≈ 0.999). All analyses use `_a`. Confirm `_b` is a redundant/sensitivity run and not a distinct condition that should be reported.

---

*Generated during scenario-comparison analysis. Source: `City500/Cost_NDVI_TCCAdjusted_Monotonic_V1/pct{10,30,50}/PD_Results/*_a_*.csv`. Supporting data: `outputs/scenario_summary.csv`, `outputs/tract_pd_10v50.csv`.*
