# Manuscript scope — "The mental health value of greening cities"

*Scoping memo for the `mh-us100-draft` Google Doc, built from the current repo state
(code/11, code/13, METHODS_city_exclusions.md, SUSPICIOUS_results_to_check.md, data/data_desc).*
*Status as of 2026-12-09; revised 2026-12-10 to follow `MANUSCRIPT_novelty.md` §5 (changes listed in §7).*

---

## 0. TL;DR

- **One paper, three questions, ~6 display items.** Target Nature Cities (follows on from Li et al. 2025,
  *Nature Cities*) **only if** the target-design result (N2) holds and the drivers result (N3) survives the
  corrected run. Otherwise npj Urban Sustainability or Environment International.
- **Proposed core message:** tree canopy buys depression benefits at a cost per averted case-year that can be
  set beside clinical care, and **how a city writes its canopy target matters as much as how big it is**.
  Targets set relative to baseline give the least new canopy to the most vulnerable tracts. Gap-closing
  targets reverse that, at a cost we quantify.
- **Efficiency–equity alignment is now a question, not a claim.** The current equity gradient is probably
  produced by the faulty exposure step plus the proportional scenario (§4a), so we test and decompose it
  rather than assert it.
- **Back in:** the absolute / 30% target, now one of several allocation rules compared at a fixed budget.
  **New:** lifecycle economics, uncertainty analysis, and a comparison with heat priorities (InVEST Urban Cooling).
- **Still out or SI:** city-specific targets (TC_loc), Current-Trend scenario, anxiety, parks/Bay Area/VGVI/OSRM.
- **Gate before writing Results:** fix the exposure step, rerun, and show cases scale with ΔNDVI (§4a).
  Every number in the current doc changes.

---

## 1. Research questions (replace the two in the doc)

| # | Question | Evidence in hand / needed |
|---|----------|---------------------------|
| RQ1 | **Magnitude, cost-effectiveness & geography.** How much depression burden can realistic canopy expansion avert in large US cities, at what lifecycle cost per averted case-year (and per QALY), how does that compare with clinical and preventive care, and where is it concentrated? | Needs the corrected run, rebased prevalence and lifecycle CEA (§4). Ecoregion / climate-tier / city-class summaries reusable once rerun |
| RQ2 | **Target design.** At a fixed budget, how do different ways of writing canopy targets (relative +x%, absolute +5 pp, gap-closing to 30% or a Tree Equity Score target, cost-effectiveness-optimal, SVI-ranked) change both returns and who receives them? | Canopy arithmetic already shows the problem: at +10%, Q1 9.8→10.8% vs Q4 4.1→4.5%, so the Q1–Q4 gap widens from 5.7 to 6.3 pp. Allocation-rule runs needed |
| RQ3 | **Drivers & heat.** What drives any alignment between cost-effectiveness and social vulnerability (density, prevalence, NDVI gained per unit canopy, planting cost), and do mental-health priorities coincide with heat priorities? | Needs the decomposition and InVEST Urban Cooling runs on the same scenario rasters |

The old RQ2, *ambition* (+10 → +30 → +50%), is no longer a question. Those runs become the dose–response
positive control and a supplement scenario set.

Drop the doc's RQ "current MH prevalence, tree cover, NDVI across US cities" as a question. It becomes
descriptive context (Fig. 1), not a finding.

---

## 2. Proposed outline

**Title options**
- *How canopy targets are written decides who gains: mental-health returns to tree planting in 72 US cities*
  (best if N2 and N3 hold)
- *Where planting trees buys the most mental health: a costed assessment of tree canopy and depression in 72 US cities*
- *What urban tree canopy is worth for depression: costs, returns and distributional value across 72 US cities*

### Introduction (~600 words)
1. Depression burden and cost in US cities; nature exposure as a modifiable determinant.
2. Canopy targets (3-30-300, city percentage goals) are now standard policy, but they are set without knowing
   their mental-health return, their cost, or who gains.
3. Gap, claimed only as a **combination**:
   - Greening HIAs mostly model mortality (e.g. Giannico et al. 2024, Italy).
   - Mental-health HIAs cover one city (Vidal Yañez et al. 2023) or whole countries (Wu et al. 2025), without
     implementation costs.
   - Costed US tree-planting ROI covers heat and air quality only (McDonald et al. 2024).
   - Nobody compares target designs for mental health against planting cost.
4. What we do and the three questions (draft paragraph in `MANUSCRIPT_novelty.md` §5). State the increment over
   Li et al. 2025 here and in the cover letter.

### Results
- **R1 Baseline context:** depression prevalence, canopy, NDVI across 72 cities → **Fig. 1**.
- **R2 Magnitude and cost-effectiveness (+10%, corrected):** averted case-years, lifecycle cost per case-year
  with uncertainty intervals, comparison with collaborative care and prevention; by city class and ecoregion.
  One sentence plus SI figure on the dose–response across +10/30/50% → **Fig. 2**.
- **R3 Target design decides who gains:** allocation rules at a fixed budget: averted case-years, cost per
  case-year, concentration index by SVI, change in the Q1–Q4 canopy gap, share of tracts reaching 30% by SVI
  quartile → **Table 1 + Fig. 3**.
- **R4 What drives alignment:** decomposition of the SVI gradient in tract cost-effectiveness into density,
  prevalence, NDVI per unit canopy and cost, under each rule → **Fig. 4**.
- **R5 Mental-health vs heat priorities; where to plant:** rank correlation and top-quintile overlap of
  MH and heat priority maps; priority cities, named only if their ranks are stable under uncertainty → **Fig. 5**.

### Discussion (~1,000 words)
1. Main finding in policy terms: cost per averted case-year beside clinical depression care. Frame as
   cost-effectiveness, not "greening pays for itself".
2. Target design: proportional targets are regressive by construction; what gap-closing targets cost.
3. Why alignment does or doesn't appear. With a single national RR it can only come from structure (density,
   deficit, cost, prevalence), never from vulnerable residents responding more. Say so.
4. Stacking with heat and air quality: overlap of priorities; stacked benefit-cost only as a sensitivity,
   because air pollution mediates part of the NDVI–depression link (double counting).
5. Limitations:
   - cross-sectional, mostly non-US exposure–response (OR→RR); NDVI ERF applied to canopy
   - PLACES is modelled lifetime ever-diagnosed prevalence, not 12-month or incidence
   - PLACES modelling shares covariates with SVI
   - single national RR
   - NLCD under-maps canopy in dense areas
   - cost transferability, especially for street trees and arid cities
   - residential exposure only
   - green gentrification
   - Florida exclusions

### Methods
Study area & sample funnel (500 → candidate cities → 72) · Health impact model (Eqs 1–5), with ΔNDVI =
scenario − baseline · NDVI–TCC GAM · Scenarios and **allocation rules (new)** · Cost matrix ·
**Lifecycle economics (new):** horizon, discounting, growth lag, survival, maintenance, perspective ·
Outcome rebasing · SVI linkage & equity statistics (concentration index, ratio-of-sums) ·
**Decomposition (new)** · **InVEST Urban Cooling comparison (new)** · **Uncertainty analysis (new)** ·
Data/code availability.

### Display items (6 main)

| Item | Content | Current file |
|------|---------|--------------|
| Fig. 1 | Baseline depression prevalence (+ canopy context) | `fig_depression_map_2panel_*` |
| Fig. 2 | Averted case-years and cost per case-year by region, city class/ecoregion inset | `map_preventable_by_region.png` (rerun) |
| Table 1 | Allocation-rule comparison at fixed budget | new |
| Fig. 3 | Allocation rules: returns vs distribution by SVI | new |
| Fig. 4 | Decomposition of the cost-effectiveness gradient by SVI quartile | new (`fig_equity_svi.png`, `fig_roi_surface_*` as inputs) |
| Fig. 5 | MH vs heat priority overlap + priority-city map | new + `fig_priority_map.png` (rerun) |

**SI:** +10/30/50% scenario table and dose–response (`scenario_summary_Table1.xlsx`,
`fig_scenario_frontier.png`, rerun), Table 2 (city class), ecoregion & climate-tier tables, GAM fit by city/tier,
cost matrix, V1 vs V2 (NLCD 22 convertible), uncertainty and sensitivity analyses, equity robustness
(`fig_equity_robustness`), targeting curve (`fig_targeting_curve_*`), excluded cities.

---

## 3. Scope decisions (in / out)

| Item | Recommendation | Why |
|---|---|---|
| Relative +10/+30/+50% | **In**, as the positive control (SI) and as the "relative" rule (+10%) in R3 | No longer the headline axis |
| TC=30 absolute target | **In (main)**, as the gap-closing rule | Reverses the 2026-12-09 advice: it is the comparison that makes N2 |
| Absolute +5 pp, Tree Equity Score target, ROI-optimal, SVI-ranked | **In (main)**, allocation-rule experiment | Tier 1 in the novelty memo; cheap once the fixed step runs |
| `LowFirst_V1` runs (prioritise low-TCC tracts) | **Reuse** as a gap-closing variant if the fixed exposure step is applied | Already set up |
| InVEST Urban Cooling on the same rasters | **In (main)** for R5 | Shows what heat-only studies cannot; stacked benefit only as sensitivity |
| Lifecycle CEA + uncertainty | **In (main)** | Without them the ROI is an annual flow over a one-off cost |
| TC_loc city targets | **Out of this paper** → SI table or separate short paper / data descriptor | Few cities, extraction still being QA'd by an RA; LLM pipeline needs its own validation |
| Current Trend (Nowak decline) | **Optional**, one paragraph in Discussion or SI | Good "cost of inaction" framing but needs new runs |
| V1 vs V2 (NLCD 22) | V1 main, V2 SI sensitivity | Matches doc comment "use v2 data to compare" |
| Anxiety | **Out** | No CDC PLACES baseline; Methods text mentions it, so trim |
| Ecoregion "NDVI–MH associations" (SI text) | **Rewrite** | Model applies one national RR; nothing is estimated by ecoregion. Ecoregions are result strata only |
| "Open, transferable tool" claim | **Methods only**, say "a method" | Becomes a claim only if canopy→NDVI is validated over 2011–2021 and the module ships in InVEST |
| Parks, Bay Area PCAs, VGVI, OSRM access | **Out** | Research-log material from other projects |

---

## 4. Blocking checks before Results are written

### 4a. Exposure step: flat scenario benefits and a built-in equity gradient (highest priority)
Preventable cases are 301,258 / 300,329 / 301,261 at +10/+30/+50% while mean ΔNDVI rises
0.0043 → 0.0152 (×3.5). The dose–response (`RR_i = exp(ln RR × 10 × ΔNDVI)`) is
**near-linear for small ΔNDVI and cannot saturate** over this range, so a genuine model run
should scale benefits roughly ×3.5.

Rough check of the size of the numbers (my assumptions: depression OR 0.931 per 0.1 NDVI
as in `code/NDVI_population_weighted.ipynb`, converted to RR ≈ 0.944 at p₀ ≈ 0.20; ~51 M
residents, ~78% adults, ~20% prevalence ≈ 8 M baseline cases):

| | +10% | +50% |
|---|---|---|
| Expected PF from reported mean ΔNDVI | ~0.25% | ~0.9% |
| Expected preventable cases | ~20k | ~70k |
| Reported | 301k | 301k |

Reported cases imply PF ≈ 3.8%, i.e. an effective ΔNDVI ≈ 0.06–0.07 in **every** scenario.
The code in this repo computes exposure change against a **fixed NDVI target**, not the scenario NDVI:
`delta_NE_i = NE_goal - ndvi_data` (`script/calculate_pd_layer.py:69`, `code/calculate_pd_layer.py:29`),
with `NE_goal = 0.3  # placeholder` (`script/Treecover_approach.py:169`, `code/calculate_pd_load_input.py:6`).
**Still to confirm with the modelling team:** whether the City500 production runs used this code.

**Why it matters for equity, not just magnitude.** Under that step, tract ROI is roughly
(NDVI shortfall) / (baseline canopy), which is mechanically highest in low-canopy, high-SVI tracts.
Our numbers fit: cases per 1,000 rise only 1.12× from SVI Q1 to Q4 while median ROI rises 4.1×, and the
"priority" quadrant holds 28.8% of cases vs 29.2% for low-SVI/high-canopy tracts. No equity, quadrant,
fixed-effects or targeting result goes into the text until the corrected run exists.

**Fix:** ΔNDVI = scenario NDVI − baseline NDVI; rerun +10/30/50%; show the dose–response as a positive control.

### 4b. Other items from SUSPICIOUS_results_to_check.md
- Texas tracts dropping to exactly 0 at +50% (#3): probably the same root cause or a NA→0 join.
- `_a` vs `_b` runs (#7): confirm `_b` is redundant.
- Florida exclusions: those cities have no PLACES prevalence (not the exposure bug). Fix the tract-vintage
  join if possible (n 72 → 76), or document fully in SI.

### 4c. Methods gaps reviewers will raise
1. **Lifecycle economics.** Health savings use an annual per-case cost (~$11k) but planting cost is
   one-off. Use a 30-yr horizon (40-yr sensitivity), 3% discounting (0/5/7%), a 10–20 yr growth ramp,
   3.5–5% annual mortality with replanting, maintenance, and societal vs payer perspective. Report NPV,
   benefit-cost ratio, and cost per averted case-year and per QALY. Expect the aggregate ratio to fall
   after the fix, so frame as cost-effectiveness.
2. **Uncertainty.** Table 2 header promises 95% CIs that don't exist. Probabilistic sensitivity analysis
   (≥1,000 draws) over the ERF, GAM error, PLACES CIs, costs, survival and SVI-stratified RR; report 95%
   intervals, P(NPV > 0) by city, and rank stability of priority cities.
3. **Cost-effectiveness by group.** Report ratio-of-sums by SVI quartile, not medians of tract ratios
   (#5 in the suspicious-results log). Define any tract-level measure separately.
4. **Outcome rebasing.** PLACES is lifetime ever-diagnosed depression (~20%) while the cost per case is
   annual, which inflates savings about 2×. Rescale with NSDUH past-year MDE or relabel. Check whether
   all-age population was multiplied by adult prevalence (~22% inflation). Call results "averted prevalent
   cases / case-years under an assumed exposure–response function", not incidence.
5. **PLACES and SVI overlap.** PLACES is modelled (MRP) from demographics that overlap SVI; say so and run a
   sensitivity with direct BRFSS or claims-based rates.
6. **Uniform RR.** Sensitivity with SVI-stratified RR (Q4 log-RR at 0.5×, 1×, 1.5× of Q1).
7. **Exposure and data sensitivity.** Alternative ERFs; population-weighted buffers vs tract mean; enhanced
   canopy data for dense areas; per-tree costs for street trees; irrigation/survival uplift in arid cities.
8. **"Land-constrained" and "canopy ceiling":** define (open doc comments).

### 4d. Wording rules
- "Efficiency–equity alignment", never "double dividend" (fixed meaning in environmental economics).
- No "diminishing returns", "pays for itself", "first depression greening HIA" or "first greening ROI".
- "Averted under an assumed exposure–response function", not an unqualified "averts".
- "A method", not "a tool", unless the Tier 3 validation is done.

---

## 5. Consistency fixes in the Google Doc

- Sample size: the doc mixes **500 / 77 / 76 / 71** cities. Use **72 cities, 14,070 tracts**
  everywhere, with a funnel figure/sentence in Methods (GAM section says 77 / 14,753).
- Table 1 and the equity paragraph still use n = 76 numbers (9.7%→4.1%, ROI 1.0→4.2, 5.3→5.8). The n = 72
  values are 9.81%→4.09%, ROI 1.08→4.43, 5.35→6.00 per 1,000 (`equity_T1_by_svi_quartile_n72.csv`), but the
  ROI and per-1,000 figures will change after the rerun (§4a). Mark them as provisional rather than swapping in.
- Table 0: TCx50 description says "30%"; keep the TC=30 row (now in scope as the gap-closing rule) and remove TC_loc.
- RQ2 text and Table 0 framing: replace "ambition" with "target design".
- Fig. 2 caption is duplicated with the "Fig. X regions" caption; merge.
- Study-area text: "500 most populous" vs "≥50,000 pop and >1,000/km²"; pick one rule.
- "Absolute change values … London land area": leftover text.
- Urban-greening-targets pipeline paragraph: Stage F sentence duplicated.
- Search the doc for "double dividend", "diminishing returns" and "pays for itself" (§4d).
- Abstract, Discussion, Author contributions empty: write last.

---

## 6. Suggested order of work

1. **Tier 0:** confirm with the modelling team which code the City500 runs used; fix the exposure step;
   rerun +10/30/50% with the positive control; resolve 4b.
2. **Tier 1:** allocation-rule experiment, decomposition, outcome rebasing, ratio-of-sums by quartile.
3. **Tier 2:** lifecycle CEA, probabilistic sensitivity analysis, InVEST Urban Cooling comparison.
4. **Venue decision:** if N2 holds and N3 survives, Nature Cities; otherwise npj Urban Sustainability or
   Environment International.
5. Regenerate tables/figures at n = 72 (or 76) from `code/11` and `code/13`.
6. Lock RQs and display items, then write Results → Methods → Intro → Discussion → Abstract.

---

## 7. Changes from the 2026-12-09 version

- RQ1 adds lifecycle cost-effectiveness and a clinical-care benchmark.
- RQ2 changes from *ambition* (+10/30/50%) to *target design* at a fixed budget; +10/30/50% move to the
  positive control and SI.
- RQ3 changes from asserting efficiency–equity alignment to testing and decomposing it, plus heat comparison.
- The absolute / 30% scenario comes back in (previously "Out").
- Table 1 and Figs. 2–5 are redefined (allocation rules, decomposition, MH vs heat); the scenario frontier
  and targeting curve move to SI.
- §4a now covers the equity artefact and cites the code lines; §4c adds lifecycle specifics, prevalence
  rebasing, PLACES–SVI overlap and stratified RR; §4d (wording rules) is new.
- The "double dividend" quadrant framing is dropped; venue is conditional on N2/N3.
