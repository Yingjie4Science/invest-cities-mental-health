# Prompt — novelty sharpening via literature review + expert panel

*Saved 2026-12-10. Run as a multi-agent workflow (3 literature scouts → gap map → 5-expert panel → synthesis).*

---

**Goal.** Sharpen the novelty of the manuscript "The mental health value of greening cities"
(target: Nature Cities; fallbacks Nature Health, PNAS, Science Advances). Find the research gaps
that are real and documented, test whether our analysis actually fills them, and come out with
2–3 defensible novelty claims plus the cheapest analyses that would make them stronger.

**Inputs (every agent reads these first).**
- `MANUSCRIPT_scope.md` (scope, RQ1–RQ3, display items, blocking issues)
- `METHODS_city_exclusions.md`, `SUSPICIOUS_results_to_check.md`
- Result tables: `scenario_summary_publication.csv`, `equity_T1_by_svi_quartile_n72.csv`,
  `data/data_desc/*.csv`
- What we have: 72 US cities and 14,070 tracts; a model linking tree canopy to NDVI to depression;
  three canopy scenarios (+10/+30/+50%); a cost for converting each land-cover type to trees;
  health-cost valuation; links to the CDC Social Vulnerability Index (SVI); a ranking of where to
  plant first.
- Known caveat: the scenario numbers may change after a pipeline fix (benefits are flat across
  scenarios). Novelty claims must not depend on the absolute numbers or on a
  "diminishing returns" result.

**Phase 1: Literature review (3 scout agents in parallel, 2015–2026, peer-reviewed plus key reports).**
Each scout covers one strand and returns 10–20 key papers, giving for each: DOI, a one-line
finding, its method and scale, and what it leaves open.
- A. Greenspace/NDVI and mental-health epidemiology: dose–response, meta-analyses,
  health impact assessments (HIAs) built on counterfactual greening (e.g. Giannico 2024, Barboza 2021),
  and NDVI vs tree canopy as the measure of exposure.
- B. Economics of urban greening: tree-planting costs, valuing health benefits, cost–benefit and
  ROI of nature-based solutions, multi-city US canopy studies (e.g. Fargione 2024, McDonald tree equity).
- C. Equity and targeting: tree or green equity, social vulnerability, green gentrification,
  canopy targets (3-30-300, city plans), and studies that prioritise where to plant.
Search with Consensus, PubMed and OpenAlex. Every citation must have a DOI that resolves, checked
with scite `verify_papers` or reference lookup. Drop anything that can't be verified. No citations from memory.

**Phase 2: Gap map (after the scouts return).**
Merge the three strands into a table with columns: gap · evidence that it's a gap (citations) ·
the closest prior work that could pre-empt us · whether our analysis fills it (yes / partly / no)
· what is missing.

**Phase 3: Expert panel (5 agents in parallel, each gets the gap map and the inputs).**
- Environmental epidemiologist: is the exposure–response chain defensible, and which claims
  overreach?
- Health economist: ROI framing, time horizon, discounting, cost per averted case compared with
  standard depression treatments.
- Ecosystem-services / InVEST modeller: what is new in the method itself (canopy→NDVI curves fitted
  per city, the land-cover cost matrix) and how far it transfers.
- Urban planning / environmental justice scholar: whether the equity result is new, how it compares
  with Tree Equity Score-style work, and its policy relevance.
- Adversarial reviewer (Nature Cities): tries to reject the paper on novelty grounds, names the
  paper that already did this, and lists what would change their mind.
Each expert returns: their top 3 novelty claims (or their reasons to doubt them), the biggest
threat, and 1–3 added analyses ranked by cost (cheap / moderate / big).

**Phase 4: Synthesis.**
Settle disagreements openly instead of averaging them. Deliver:
1. 2–3 ranked novelty claims, each with supporting citations and the closest competing paper
2. The gap map
3. Threats and how to answer them
4. Added analyses worth doing, ordered by value for effort
5. Revised framing: title options, a one-paragraph "what's new" statement, and the last
   paragraph of the Introduction

**Output.** `MANUSCRIPT_novelty.md` in the repo, a BibTeX file of the verified references
(`refs_novelty.bib`), and on approval a new tab in the Google Doc.

**Constraints.** Stay under 9 agents. Don't change any analysis code. Flag when a claim depends
on numbers that are still pending the pipeline fix.
