# Novelty memo — "The mental health value of greening cities"

*Produced 2026-12-10 from the prompt in `PROMPT_novelty.md`: 3 literature scouts → gap map → 5-expert panel
(environmental epidemiologist, health economist, ecosystem-services/InVEST modeller, urban-planning/environmental-justice
scholar, adversarial Nature Cities reviewer) → synthesis. The experts are AI agents, not real reviewers.
Every reference was DOI-checked by the agent that found it; all 89 resolve on Crossref and are in `refs_novelty.bib`.*

---

## 0. Bottom line

1. **The novelty is real only as a combination.** No published study does a canopy-scenario, tract-level,
   multi-city depression health impact assessment (HIA) costed against planting. But each piece has a precedent:
   - Vidal Yañez et al. 2023: costed mental-health HIA, one city
   - Wu et al. 2025: global, national-level depression burden preventable by greenness
   - McDonald et al. 2024: costed US tree-planting ROI, heat
   - Martin et al. 2024: converting canopy to NDVI
   
   Avoid any "first depression greening HIA" or "first greening ROI" claim.
2. **Panel verdicts:** four experts rated novelty *moderate*. The adversarial reviewer rated it *weak*: reject as written,
   moving to major revision only under specific conditions (§3). The reviewer's fallback venue was a field journal
   (npj Urban Sustainability, Environment International).
3. **The equity headline may be built in by the code, not found in the data.** All five experts, working independently,
   flagged this. The code does two things:
   - Benefit is computed against a fixed NDVI target: `delta_NE_i = NE_goal - ndvi_data`.
   - The +10% scenario adds canopy in proportion to the baseline.
   
   Together these make tract ROI roughly proportional to (NDVI shortfall) / (baseline canopy). That ratio is
   mechanically highest in low-canopy tracts, and those are the high-SVI tracts. Our own numbers fit this:
   - Preventable cases per 1,000 rise only **1.12×** from SVI Q1 to Q4, while median ROI rises **4.1×**.
     So the gradient sits in the cost denominator.
   - The "priority" quadrant holds 28.8% of cases, about the same as the low-SVI/high-canopy quadrant (29.2%).
     Only the ROI differs.
   - "82% of cases for 25% of budget" is the greedy solution to that ratio, so it is close to a tautology.
   
   **No equity, quadrant, fixed-effects or targeting result should go into the text until the corrected run exists.**
4. **What I checked in the code, and what is still open.** I confirmed the fixed-target line in this repo:
   `script/calculate_pd_layer.py:69` and `code/calculate_pd_layer.py:29`, with placeholder targets
   `NE_goal = 0.3` in `script/Treecover_approach.py:169` and `code/calculate_pd_load_input.py:6`.
   **Not yet confirmed:** whether the City500 production runs on the shared drive used this code. That is the decisive
   check for the modelling team.
   (One expert guessed the four Florida zeros come from the same bug. They don't: we verified earlier that those cities
   have no prevalence data.)
5. **The most robust and distinctive claim surfaced from the panel, not from our draft** (N2 below). How a city
   writes its canopy target decides who gains, and relative "+x% of baseline" targets are regressive by construction.
   This does not depend on the faulty step, and it reverses my earlier advice to drop the absolute-target scenario.

---

## 1. Ranked novelty claims

### N1 — Lifecycle-costed depression returns to canopy, benchmarked against clinical care *(strength 3/5; design is robust, magnitudes pending)*
> Across 14,070 tracts in 72 large US cities, we provide the first costed, tract-resolved assessment of the depression
> pathway of tree-canopy expansion. We report discounted cost per averted depression case-year (and per QALY) with full
> uncertainty, and benchmark it against clinical and preventive depression interventions.

- **Why it's new:**
  - Mental-health HIAs are single-city or national-level and uncosted (Vidal Yañez 2023; Wu 2025).
  - Costed tree ROI covers heat and PM only (McDonald 2024; Kroeger 2018).
  - No greening study has put canopy on the same cost-per-QALY scale as collaborative care or prevention
    (Grochtdreis 2015; Le 2021).
- **Conditions:**
  - Fix the health-impact step.
  - Replace the one-year "ROI" with lifecycle cost-benefit and cost-effectiveness analysis (§4, Tier 2).
  - Rebase prevalence (§2).
  - Frame as cost-effectiveness, not "greening pays for itself". All experts expect the aggregate ratio to fall
    after the fix: roughly 0.06–0.08 on an annual basis, or a societal benefit-cost ratio of roughly 0.3–1.5 over the
    tree lifecycle.

### N2 — How canopy targets are written decides who gains *(strength 3/5; robust; recommended to promote to a headline)*
> Canopy targets set relative to baseline (+10/30/50%) give the least new canopy to the most socially vulnerable tracts.
> At the same budget, absolute or gap-closing targets (to 30% canopy or a Tree Equity Score target) reverse this, at a
> quantified change in cost per averted depression case-year.

- **The canopy arithmetic already holds.** At +10%, median canopy goes 9.8 → 10.8% in Q1 and 4.1 → 4.5% in Q4, so the
  Q1–Q4 gap widens from 5.7 to 6.3 percentage points.
- **Why it's new:**
  - 3-30-300 and city percentage goals are normative and uncosted (Konijnendijk 2023; Browning 2024).
  - Kondo 2020 and Iungman 2023 model a single 30% target for mortality or heat, without costs.
  - Martin 2025 compares allocation rules for mortality, outside the US, without planting costs.
- **Support:** raised independently by the epidemiologist, the planner, the modeller and the reviewer.
  Fills gaps G5 and G8.

### N3 — What drives efficiency–equity alignment for mental health, and where it differs from heat *(strength 2–3/5; conditional on the corrected run)*
> After correcting the exposure step, we decompose the SVI gradient in tract cost-effectiveness into population density,
> baseline prevalence, NDVI gained per unit canopy and planting cost. We show whether depression priorities coincide
> with or diverge from heat-ROI priorities, and how much stacking the two changes where cities should plant.

- **Why it's new:** McDonald 2024 and Zhou 2021 report the alignment for heat but never break it into its drivers.
  The decomposition can come out either way, which is what makes it a finding. Showing whether mental-health and heat
  priority maps diverge (for example, Great Plains or cooler cities) is something heat-only work cannot show.
- **Conditions:**
  - Do not use "double dividend". It has a fixed meaning in environmental economics. Say
    "efficiency–equity alignment" instead.
  - The uniform relative risk means alignment can only come from structure (density, deficit, cost, prevalence),
    never from vulnerable residents responding more. Say so.

### Demoted
**C3 "open, transferable tool"** (2–3/5). Claim "a method", not "a tool", unless two things happen:
- The canopy→NDVI curves are validated against observed 2011–2021 canopy and NDVI change.
- The GAM, constraints and cost module ship in an InVEST release.

Urban InVEST (Hamel 2021) and the ecosystem-service framing of mental health (Bratman 2019) already exist.

### Disagreements, settled openly
| Issue | Positions | Resolution |
|---|---|---|
| Method novelty as headline | Modeller: yes, if validated. Reviewer: incremental tooling | Supplement and methods only, unless the validation (Tier 3) is done |
| Stacking with heat | Modeller, economist, planner: core extension. Reviewer: risk of double counting, since air pollution mediates about half of the NDVI–depression link (Wang 2024) | Main text: overlap and rank correlation of the two priority maps. Stacked benefit-cost ratio only as a sensitivity, with a mediation-based discount |
| Size of ROI after fix | Annual ~0.06–0.08 (epidemiologist, reviewer); lifecycle societal benefit-cost ratio 0.3–1.5, payer far lower (economist) | All agree: headline cost per case-year and NPV, and report targeted tracts separately |
| Journal fit | Reviewer: field journal unless N2/N3 survive. Others: Nature Cities possible | Keep Nature Cities as target only if N2 holds and N3 survives the rerun; otherwise npj Urban Sustainability or Environment International |
| Causal language | All | Decision-support HIA "under an assumed exposure–response function". Avoid unqualified "averts" |

---

## 2. Threats and how to answer them

| Threat | Source | Answer |
|---|---|---|
| "McDonald 2024 with a depression ERF swapped in" (all 5 named this the biggest threat) | McDonald et al. 2024, 10.1038/s42949-024-00150-3 | Cite as confirmation, then show what heat cannot: N2 target design, N3 decomposition, MH-vs-heat rank divergence. Adopt McDonald-style lifecycle costs so the two are comparable |
| "First mental-health greening HIA" is pre-empted | Vidal Yañez 2023 (10.1016/j.envint.2023.107880); Wu 2025 (10.7189/jogh.15.04280) | Claim only the combination: canopy-scenario, costed, within-city, multi-city US |
| Equity gradient built in by the code | Pipeline | Fix the step. Add a positive control (cases scale with ΔNDVI). Use non-regressive scenarios. Decompose |
| ROI misspecified (an annual flow divided by a one-off cost) | Economist, reviewer | Lifecycle NPV / benefit-cost ratio / cost per case-year, 30-yr horizon, 3% (0–7%) discounting, growth lag, survival, maintenance; societal vs payer perspective (Sanders 2016) |
| Prevalence mismatch | Epidemiologist, economist | CDC PLACES measures *lifetime ever-diagnosed* depression (~20%), but cost per case is annual, per 12-month case, so savings are inflated about 2×. Rescale with NSDUH past-year major depressive episode (MDE) rates or relabel the outcome. Also check whether all-age population was multiplied by an adult prevalence (≈22% inflation) |
| PLACES uses the same covariates as SVI | Greenlund 2022 (10.5888/pcd19.210459); Zhang 2015 (10.1093/aje/kwv002) | PLACES estimates are modelled (MRP) from demographics that overlap SVI. Say so. Sensitivity with direct BRFSS or claims-based rates. Note that under-diagnosis in high-SVI tracts biases *against* the equity result |
| Uniform RR across SES | Rigolon 2021; Brown 2018 (10.3390/ijerph15030430) vs Beyer 2026 | SVI-stratified RR scenarios (Q4 log-RR at 0.5×, 1× and 1.5× of Q1) |
| NDVI ERF applied to canopy, from cross-sectional and mostly non-US studies | Liu 2023; Astell-Burt & Feng 2019; Yi 2025 | Alternative ERFs: Zhang 2024; incidence-based Banay 2019 (10.1289/EHP1229); canopy-specific upper bound. Monte Carlo. Report results per percentage point of canopy |
| Priority cities are arid (Fresno, El Paso, San Bernardino) | Modeller, planner | Add an irrigation and survival cost uplift in dry tiers. Flag that the ERF comes from humid settings. Don't headline these cities until rankings prove stable |
| NLCD tree-canopy data under-maps canopy in dense areas | Heris 2022 (10.3390/rs14051219) | Sensitivity with Corro 2025 enhanced canopy data (10.1038/s41597-025-04816-0) |
| Per-m² ground-cover cost matrix misprices street trees, whose crowns overhang pavement | Modeller | Per-tree lifecycle cost (McPherson 2005; Song 2018) as the main case or a sensitivity; source-traceable cost table |
| Green gentrification | Donovan 2021 (10.1016/j.forpol.2020.102387); Anguelovski 2022 | Overlay displacement risk; report the share of benefit in high-risk tracts |
| Florida exclusions look selective | Reviewer | Repair the tract-vintage join (n 72 → 76), or document it fully in the supplement |
| Overlap with your own Nature Cities 2025 paper | Reviewer | State the increment in the cover letter and Introduction |

---

## 3. What would move Reviewer 2 to "major revision"

1. Corrected exposure step, with a positive control showing cases scale with ΔNDVI.
2. Equity and targeting re-run under absolute or fixed-budget scenarios, plus a decomposition of the ROI gradient.
3. A mental-health priority map that differs materially from heat priorities, with a double-counting adjustment.
4. Lifecycle NPV and Monte Carlo P(benefit-cost ratio > 1) by city.

---

## 4. Added analyses, ordered by value for effort

**Tier 0 — blocking**
- Fix the exposure step so that ΔNDVI = scenario NDVI − baseline NDVI.
- Re-run +10/+30/+50%, show the dose–response as a positive control, and re-estimate every equity and targeting result.

**Tier 1 — cheap, high impact**
1. **Allocation-rule experiment at fixed budget** (4 of 5 experts). Compare:
   - relative +x%
   - absolute +5 percentage points
   - gap-closing to 30% where plantable
   - gap-closing to the Tree Equity Score target
   - ROI-optimal
   - SVI-ranked
   
   For each, report averted case-years, cost per case-year, the Erreygers concentration index by SVI, the change in the
   Q1–Q4 canopy gap, and the share of tracts reaching 30% by SVI quartile. **This is N2.**
2. **Shapley / log-additive decomposition of the ROI gradient.** Split log ROI into ΔNDVI/ΔTCC, prevalence,
   adult population density and unit cost, by SVI quartile, under each rule. Add a concentration index of averted
   cases. **This is N3.**
3. **Rebase the outcome.** Past-year scaling or relabelling, adult population check, and US cost per case
   (Greenberg 2023) vs Christensen 2020.
4. **Report ratio-of-sums cost-effectiveness by quartile, not medians of tract ratios.**

**Tier 2 — moderate cost, high impact**
5. **Lifecycle cost-benefit and cost-effectiveness analysis:**
   - 30-yr horizon (40-yr sensitivity), 3% discounting (0/5/7%)
   - growth ramp of 10–20 yr
   - annual mortality of 3.5–5% with replanting (Roman & Scatena 2011; Hilbert 2019)
   - maintenance
   - societal vs payer perspective
   - cost per case-year and per QALY, benchmarked against collaborative care and prevention (**N1**)
6. **Probabilistic sensitivity analysis (≥1,000 draws)** over the ERF, GAM error, PLACES confidence intervals,
   costs, survival and SVI-stratified RR. Report 95% intervals, P(NPV > 0) per city, rank stability of priority cities,
   and Sobol / EVPPI indices.
7. **Heat vs mental health.** Run InVEST Urban Cooling on the same scenario rasters. Report within- and between-city
   rank correlation of heat-ROI and MH-ROI, top-quintile overlap, and a stacked benefit-cost ratio with a mediation
   discount (**N3**).
8. **Exposure sensitivity.** Population-weighted ΔNDVI in 300/500/1,000 m buffers vs tract mean; canopy-only ERF.

**Tier 3 — bigger**
9. **Validate canopy→NDVI over time.** Feed observed NLCD canopy change (2011–2021) through each city's GAM, compare
   predicted with observed Landsat NDVI change, and add leave-one-city-out cross-validation. Needed if C3 is to be a claim.
10. **Benchmark against the Tree Equity Score and real planting.** Overlap of top ROI vs top TES tracts. Delivery gap
    using NYC, Philadelphia and LA planting records (Locke & Grove 2014; Garrison 2018).
11. Canopy-data sensitivity (Corro 2025; Tolan 2024 1 m canopy height), a displacement overlay, and a US panel slope of
    PLACES/BRFSS depression on NDVI.

---

## 5. Revised framing

**Title options**
- *How canopy targets are written decides who gains: mental-health returns to tree planting in 72 US cities*
  (best if N2 and N3 hold)
- *Where planting trees buys the most mental health: a costed assessment of tree canopy and depression in 72 US cities*
- *What urban tree canopy is worth for depression: costs, returns and distributional value across 72 US cities*

**What's new (draft, with placeholders)**
> Tree-canopy goals are now standard urban policy, yet cities set them without knowing their mental-health return, their
> cost, or who gains. Health impact assessments of greening have mostly modelled mortality. The few mental-health
> assessments cover a single city or whole countries without implementation costs, and costed tree-planting analyses
> have considered only heat and air quality. We price the depression pathway of canopy expansion across 14,070 tracts in
> 72 US cities, linking canopy scenarios to vegetation greenness through city-specific models, and set avoided depression
> burden against lifecycle planting costs. We find that [X] averted depression case-years per US$1M are achievable, which
> is [comparable to / above] the cost-effectiveness of collaborative care, in [Y]% of tracts. We also find that the way a
> target is written matters as much as its size. Proportional targets widen canopy gaps, while gap-closing allocations
> deliver [Z]× more averted cases per dollar to the most vulnerable neighbourhoods. This advantage is driven by
> [density / planting cost / canopy deficit] rather than by any assumed difference in response.

**Last paragraph of the Introduction (draft)**
> Here we ask three questions. First, how much depression burden can realistic canopy expansion avert in large US cities,
> and at what lifecycle cost per averted case-year? Second, how do different ways of writing canopy targets (relative,
> absolute, gap-closing and cost-effectiveness-optimal) change both returns and who receives them? Third, what drives
> any alignment between cost-effectiveness and social vulnerability, and do mental-health priorities coincide with those
> for heat? We combine the InVEST Urban Mental Health model with city-specific canopy-to-NDVI models, a land-cover-specific
> planting-cost matrix, and the CDC Social Vulnerability Index, and propagate uncertainty from exposure–response, canopy
> translation and cost inputs throughout.

**Changes to `MANUSCRIPT_scope.md` this implies**
- RQ2 becomes *target design* (relative vs absolute vs gap-closing at fixed budget), replacing *ambition*
  (+10/30/50%). **Bring the absolute / 30% scenario back** (I had recommended cutting it).
- Drop "double dividend" and any "diminishing returns" or "pays for itself" language.
- Add an uncertainty section and lifecycle economics to Methods.
- Fig. 3 becomes the allocation-rule comparison. Fig. 4/5 become decomposition plus MH-vs-heat overlap.

---

## 6. Gap map (from the literature scouts)

| # | Gap | Closest prior work | We fill it? | Missing |
|---|---|---|---|---|
| G1 | Greening HIAs model mortality; no US multi-city tract-level mental-health HIA | Vidal Yañez 2023; Wu 2025; Giannico 2024; Kondo 2020; Martin 2025; Iungman 2023 | Yes | Claim the combination only |
| G2 | No mental-health HIA costed against implementation | McDonald 2024 (heat); Kroeger 2018 | Yes | Lifecycle costing, perspective, prevalence rebasing |
| G3 | Efficiency–equity alignment untested for mental health across cities | McDonald 2024; Zhou 2021; Martin 2025; Lee 2026 | Partly | Corrected run, decomposition, SVI-stratified RR, equality metrics, gentrification |
| G4 | Policy lever is canopy, ERF is NDVI | Martin 2024 GeoHealth (city-level conversion) | Partly | Validation over time, alternative ERFs |
| G5 | Canopy targets (30%, 3-30-300) lack health-return and cost evidence | Kondo 2020; Iungman 2023; Konijnendijk 2023; Browning 2024 | Partly → **N2** | Allocation-rule experiment |
| G6 | Causal evidence thin | South 2018 RCT; mixed replication | No | Decision-support framing, uncertainty |
| G7 | No benchmark against clinical depression care | Grochtdreis 2015; Le 2021 | Partly → **N1** | Cost per case-year / QALY |
| G8 | Planting programmes lack quantitative equity benchmarks | Garrison 2018; Locke & Grove 2014 | Partly | Priority maps, TES overlap, delivery gap |

### Key references (full set: `refs_novelty.bib`, 89 entries)
Vidal Yañez 2023 (10.1016/j.envint.2023.107880) · Wu 2025 (10.7189/jogh.15.04280) · McDonald 2024
(10.1038/s42949-024-00150-3) · Kondo 2020 (10.1016/s2542-5196(20)30058-9) · Martin 2025 (10.1016/S2542-5196(25)00053-1) ·
Martin 2024 (10.1029/2023gh000996) · Giannico 2024 (10.1038/s41467-024-54388-7) · Iungman 2023 (10.1016/S0140-6736(22)02585-5) ·
Zhou 2021 (10.1016/j.oneear.2021.11.010) · Lee 2026 (10.1016/j.ese.2026.100758) · Liu 2023 (10.1016/j.envres.2023.116303) ·
Astell-Burt & Feng 2019 (10.1001/jamanetworkopen.2019.8209) · Astell-Burt 2021 (10.1016/j.socscimed.2021.114503) ·
Greenberg 2023 (10.1007/s12325-023-02622-x) · Cookson 2021 (10.1016/j.jval.2020.10.001) · Sanders 2016 (10.1001/jama.2016.12195) ·
Konijnendijk 2023 (10.1007/s11676-022-01523-z) · Anguelovski 2022 (10.1038/s41467-022-31572-1) · Greenlund 2022
(10.5888/pcd19.210459) · Wang 2024 (10.1038/s44220-024-00227-z) · Heris 2022 (10.3390/rs14051219) · Hamel 2021
(10.1038/s42949-021-00027-9).
