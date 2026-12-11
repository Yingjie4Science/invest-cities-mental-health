# Methods note — study-city sample and exclusions (n = 72)

*Ready-to-adapt text for the manuscript Methods, plus the underlying rationale and files.*

## Draft Methods text

> **Study sample.** The analysis covered the principal incorporated places of large US metropolitan areas. Of the 76 candidate cities initially modelled, four — Orlando, Fort Lauderdale, Miami, and Hialeah (all in Florida) — were excluded because the baseline depression-prevalence layer (CDC PLACES 2021, census-tract level) contained no usable prevalence estimate for any of their tracts: every tract returned a missing value (`NA`), and prevalence coded as 0 was likewise treated as missing. Because the preventable-cases calculation is undefined without a baseline prevalence and population at risk, these four cities produced zero modelled preventable cases across all tracts and were removed from both the preventable-disease model runs and all result summaries. The final analytic sample was **72 cities (14,070 census tracts)**. Excluding these cities does not change the estimated preventable-case totals (their modelled contribution was zero) but removes ~US$94 million of implementation cost that would otherwise have been attributed to zero benefit; return on investment for the +10% scenario rises marginally from 0.93 to 0.95.

## Rationale / diagnosis

- The four cities returned `pd_cases = 0` in **100% of their tracts** across all three greening scenarios, despite modelled canopy increase, positive ΔNDVI, and non-zero implementation cost — internally inconsistent with the model logic.
- Robust join to `prevalence_rate_usa_2021.shp` confirmed **0 tracts with a valid (>0, non-NA) depression prevalence** in each of the four cities (Orlando 0/81, Fort Lauderdale 0/54, Miami 0/130, Hialeah 0/61). Control cities are unaffected (e.g., New York 1,902/2,216; Houston 362/850 tracts with prevalence).
- Cause is a source-data coverage gap (a tract-GEOID vintage mismatch between the greening model's tract set and the 2021 prevalence layer), not a real dose–response result. If the modelling team later reconciles tract vintages and obtains valid baseline prevalence for these cities, they can be reinstated (n → up to 76).

## Exclusion rule (applied consistently)

A city is excluded if **no tract** within it has a valid baseline depression prevalence in the source layer (prevalence missing/`NA`, or coded 0 = missing). Applied to the preventable-disease model scope and every downstream summary/figure/table.

## Files

- `results/tables/2026-07_june-run/excluded_cities.csv` — the 4 excluded cities (GEOID, name, reason).
- `results/tables/2026-07_june-run/study_cities_n72.csv` — the 72 retained study cities.
- `results/tables/2026-07_june-run/scenario_summary_Table1.xlsx`, `results/tables/2026-07_june-run/scenario_summary_publication.csv` — regenerated at n = 72.
- `results/figures/fig_scenario_frontier.png`, `results/figures/fig_scenario_targeting.png` — regenerated at n = 72.
- `code/13-scenario-comparison.Rmd` — applies the `excl_cities` filter (documented in-script).
- `docs/methods/SUSPICIOUS_results_to_check.md` (item 3b) — full diagnosis and resolution.

## Regenerated at n = 72 (done)

All earlier deliverables have been refreshed to n = 72 by adding the `excl_cities`
filter at the data-loading stage of `code/11-summary-by-citylevel-ecoregion.Rmd`
(so every downstream table/figure inherits it). Updated outputs:

- `results/tables/2026-07_june-run/preventable_cases_by_city_level.xlsx` — city-size classification (n cities: <250k 16, 250k–500k 29, 500k–1M 18, ≥1M 9; total 72).
- `results/figures/fig_equity_svi.png` + `results/tables/2026-07_june-run/equity_T1_by_svi_quartile_n72.csv` — equity 4-panel and quartile table (gap ~58%, ROI 1.1 → 4.4 across Q1→Q4; per-capita 5.4 → 6.0).
- `results/figures/map_preventable_by_region.png` — regional map (72 points).
- `results/figures/fig_priority_map.png` — bivariate priority map (72 cities; Miami/Hialeah removed).
- `results/tables/2026-07_june-run/scenario_summary_Table1.xlsx`, both scenario figures — already at n = 72.

Effect on totals throughout: preventable cases unchanged (excluded cities ≈ 0), cost −$94M at +10%, ROI 0.93 → 0.95. The depression-prevalence map already excluded these cities via its inner join. The interaction-model and targeting/robustness equity panels (Section 8g–8h) will re-run at n = 72 automatically from the filtered `dat`; regenerate their PNGs when convenient.
