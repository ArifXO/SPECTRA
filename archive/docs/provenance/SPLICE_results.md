# result_report.md — SPLICE Living Results & Hypothesis Report

**Last updated:** 2026-06-10 (Stage 1 — Criteo cardinality evidence completed)
**Git commit:** no git repository initialized yet — stated explicitly per reporting rules
**Seeds (full runs):** [42, 1337, 2024, 7, 9001]

Source of truth: `runs/results/<run_name>/*.csv` and verdict files. Numbers reported as-is.
Smoke and spec runs are de-risking only and are NOT gate evidence (unless a gate says a spec
is decisive — none currently do).

## Gate status table

| Gate | Question | Spec done? | Full sweep done? | Verdict | Commit |
|------|----------|-----------|------------------|---------|--------|
| H0 | SSL ≥ supervised-low-label? | **yes — PASS 5/5** | n/a (spec is decisive for H0) | **PASS** | no git repo |
| H1 | KAN warp > random AND > equal-param MLP warp (the moat)? | **yes — FAIL 0/4** | **yes (amended, GPU, 100 ep) — FAIL 0/4** | **FAIL — CLOSED** | no git repo |
| H2 | KAN warp > SCARF + low-label wins? | no | no | — | — |
| H3 | (fallback) full-KAN ≥ SimCLR-MLP? | yes (STOP→debug→pass) | **yes — FAIL 0/5** | **FAIL** | c5b21307 / 31969dd |
| H4 | advantage scales with cardinality (Adult control)? | no | no | — | — |
| H5 | monotonicity-ON ≥ OFF on probe? | no | no | — | — |

## Stage 1 — dataset cardinality evidence (premise for H1/H4)

Computed from the loaders on the TRAIN split (seed 42, val/test 15%/15% per
`configs/data/*.yaml`); artifacts at `data/processed/<name>/cardinality.json`.
Not a hypothesis verdict — this is the empirical grounding the Playbook's
Stage-1 STOP gate requires.

| dataset | arm | #cat | max card | median | top features |
|---|---|---:|---:|---:|---|
| amazon | high_card | 9 | 6199 | 329 | RESOURCE=6199, MGR_ID=3916, ROLE_FAMILY_DESC=2107 |
| kddcup09 | high_card | 38 | 12129 | 17 | Var200=12129, Var214=12129, Var217=11628 |
| open_payments | high_card | 5 | 3704 | 1382 | Device/Supply name=3704, Drug/Biological name=1999, Manufacturer/GPO name=1382 |
| kick | high_card | 18 | 999 | 9 | Model=999, SubModel=806, VNZIP1=149 |
| adult | low_card | 8 | 42 | 8 | native-country=42, education=16, occupation=15 |
| criteo_subset | high_card | 26 | 131316 | 2321 | C3=131316, C12=114253, C21=104322 |

**Claude Code interpretation:** the Stage-1 STOP gate premise holds. Criteo
(131,316), kddcup09 (12,129), amazon (6,199), and open_payments (3,704) have
genuinely high-cardinality driver features, while the Adult control is low
(max 42, at the Playbook's "<~40" boundary — driven by native-country). kick
is the weakest "high-card" member (max 999); H4's cardinality gradient should
benefit from this spread rather than suffer. The five fetched sets are pinned
OpenML versions (IDs in `data/raw/*/*.schema.json`). Criteo is canonical DAC
v1 from Kaggle mirror `mrkmakr/criteo-dataset`; configured subset = first
500,000 rows; full `train.txt` SHA-256 =
`F09CCDC7E76403030CD56455B8C16FDE6A2AB73A9E3736A1563FFB0CD02D68FB`.

## H0 — premise: **PASS (5/5 datasets, seeds [42, 1337, 2024])**

**Protocol (decision-grade SPEC per Playbook Stage 4):** SimCLR-MLP (random-corruption
ρ=0.6, MLP 256-256-128 encoder, NT-Xent τ=0.5, 20 epochs, B=512) linear-probed on the
frozen representation vs the SAME encoder architecture trained from scratch on a
stratified 1% of train labels (60 epochs). Param match is exact (identical encoder).
Artifacts: `runs/results/spec_h0/h0.csv`, `h0_verdict.md`; per-run R8 sets under
`runs/checkpoints/spec_h0_*`. No git repository — stated explicitly.

| dataset | SSL probe (mean) | supervised-1% (mean) | margin |
|---|---|---|---|
| amazon | 0.5973 | 0.5210 | +0.076 |
| kddcup09 | 0.7746 | 0.5285 | +0.246 |
| open_payments | 0.7994 | 0.6246 | +0.175 |
| kick | 0.7381 | 0.6590 | +0.079 |
| criteo_subset | 0.7222 | 0.6277 | +0.095 |

**Claude Code interpretation:** the SSL premise holds decisively — 5/5 against a 3/5
threshold, every seed individually consistent (no dataset has a losing seed on the SSL
side except supervised volatility, e.g. open_payments sup-1% ranges 0.49–0.71). The
largest SSL advantage is on kddcup09 (+0.25), the heaviest-missingness, highest-feature-
count dataset, where 1% labels (~350 rows) leave the supervised model near chance.
Amazon's absolute SSL probe (0.60) is the weakest — plausibly because all 9 features are
extreme-cardinality IDs that random corruption handles poorly; that is precisely the gap
the KAN warp (H1) targets. Caveat: 20-epoch SSL is the spec budget; full-sweep numbers
may rise.

## H1 — the moat (decisive): **FAIL (Stage-7 gate, seeds [42,1337,2024,7,9001], 20-epoch spec budget)**

**Protocol:** 3 param-matched arms × 4 high-card gate datasets × 5 seeds (60 runs);
mlp_warp re-matched to the fitted kan_warp per dataset+seed (±15% asserted; e.g. amazon
79 vs 78 params). Seed-paired bootstrap, one-sided, B=10000. Artifacts:
`runs/results/spec_h1/h1.csv`, `h1_verdict.md`. No git repository — stated explicitly.

| dataset | random | kan_warp | mlp_warp | Δkan−rc (pp) | p | Δkan−mlp (pp) | p |
|---|---|---|---|---|---|---|---|
| amazon | 0.5975±0.0113 | 0.5968±0.0144 | 0.5862±0.0153 | −0.08 | 0.59 | **+1.06** | **0.0003** |
| kddcup09 | 0.7690±0.0160 | 0.6617±0.0147 | 0.7086±0.0450 | −10.73 | 1.00 | −4.69 | 0.98 |
| open_payments | 0.7988±0.0106 | 0.7915±0.0115 | 0.7809±0.0060 | −0.73 | 1.00 | **+1.06** | **0.0001** |
| kick | 0.7358±0.0096 | 0.6861±0.0084 | 0.6849±0.0068 | −4.97 | 1.00 | +0.12 | 0.37 |

Pre-registered rule (both mean margins ≥1.0 pp AND ≥3/4 individually significant):
mean vs random **−4.13 pp**, mean vs equal-param MLP warp **−0.61 pp**, significant 0/4
→ **H1 FAIL**. Per the Playbook this is a planned outcome: proceed to H3 (full-KAN
components) as the fallback positive result.

### Amended full run (pre-declared one shot; 100 epochs, warp_scope=categorical, GPU)

Protocol amendment declared in Deviations BEFORE running; same arms/datasets/seeds/rule.
Artifacts: `runs/results/sweep_h1/{h1.csv,h1_verdict.md}`. RTX 3060; GPU RNG ⇒ numbers
not bitwise-comparable to the CPU spec run, internally consistent across arms.

| dataset | random | kan_warp | mlp_warp | Δkan−rc (pp) | Δkan−mlp (pp) |
|---|---|---|---|---|---|
| amazon | 0.6161±0.0146 | 0.5978±0.0151 | 0.5643±0.0230 | −1.83 | **+3.35 (p=0.0001)** |
| kddcup09 | 0.7518±0.0130 | 0.7406±0.0039 | 0.7268±0.0128 | −1.11 | **+1.39 (p=0.0056)** |
| open_payments | 0.8089±0.0091 | 0.7967±0.0099 | 0.5320±0.0640 | −1.22 | **+26.47 (p=0.0001)** |
| kick | 0.7494±0.0058 | 0.6586±0.0035 | 0.6584±0.0042 | −9.08 | +0.02 (n.s.) |

Mean: vs random **−3.31 pp**; vs equal-param MLP warp **+7.81 pp**; 0/4 significant on
both comparisons → **H1 FAIL. Gate CLOSED** (the amendment was one shot). Next: Stage
12 / H3 fallback.

**Claude Code interpretation of the amended run:** the categorical-only scope fixed
kddcup09 (−10.7 → −1.1 pp vs random) but the warp family still loses to corruption on
every dataset, and badly on kick (−9.1). Meanwhile the spline-vs-matched-MLP signal got
STRONGER at full budget: kan_warp > mlp_warp on 3/4, individually significant, with the
MLP warp collapsing outright on open_payments (0.532±0.064 — its unconstrained warp
destroys the code axis; the monotone spline does not). So the structural claim "a KAN
spline is the right *warp*" has real support; the thesis-level claim "warping is the
right *augmentation*" is what failed.

**Claude Code interpretation (Stage-7 spec run, preserved):**
1. The headline failure is driven by the warp-vs-corruption comparison, and it is
   strongly dataset-structured: on the two numeric-heavy datasets the warp family
   collapses (kddcup09, 190 numeric features: −10.7 pp; kick, 14 numeric: −5.0 pp),
   while on the two pure-categorical datasets it is at parity with random corruption
   (amazon −0.08, open_payments −0.73, both n.s.).
2. The *structural* comparison the moat is about — kan_warp vs its equal-param MLP
   control — shows kan ahead on 3/4 datasets, individually significant on the two
   pure-categorical ones (+1.06 pp each, p≤0.0003). The spline beats the matched MLP
   warp exactly where the thesis says it should (high-cardinality code axes), but the
   warp *family* underperforms corruption overall, so the pre-registered H1 still fails.
3. Caveats: 20-epoch spec budget; σ=1.0 was strength-matched on amazon's [0,1] code
   axis — on standardized numeric axes the same σ implies much larger effective warps,
   a plausible mechanism for (1). Any re-run with a revised protocol (e.g. warping only
   categorical axes, per the Explainer's design intent) must be declared as a protocol
   amendment BEFORE running, not tuned post-hoc.

**Stage-5 dry-run diagnostic (de-risk only, NOT gate evidence):** 1 seed (42), amazon,
20 epochs. First attempt hit the Playbook STOP — kan_warp 0.5876 < random_corruption
0.6043 at the scaffold default σ=0.1, where mean view divergence was 0.0077 vs the
baseline's 0.1395 (~18× weaker augmentation). Strength grid: σ=0.3 → 0.5838,
**σ=1.0 → 0.6148**, σ=2.0 → 0.6014; σ=1.0+ρ=0.3 → 0.5999. With σ=1.0 (now the config
default) the official dry run passes: **kan_warp 0.6148 vs random_corruption 0.6043
(Δ +0.0105)** — `runs/results/spec_h1_dry/spec.csv`. Interpretation: the warp competes
once augmentation *strength* is matched to the baseline; H1 will then isolate
augmentation *structure*. 1-seed margins this size are within seed noise — only the
Stage-7 5-seed sweep decides H1.

## H2 — SCARF + low-label
(pending)

## H3 — fallback full-KAN: **FAIL (0/5)** · exploratory arm: **FAIL (2/5)**

**Protocol (Stage 12, amendment commit c5b21307; implementation commit 31969dd):**
5 SSL datasets × seeds [42,1337,2024,7,9001], 100 epochs, GPU. Model-level R1: KAN
encoder hidden width solved per dataset+seed to the MLP encoder+head budget (G=3;
±15% asserted). Baseline = the 20 protocol-identical GPU sweep_h1 runs (run_names in
`h3.csv` `source` column) + 5 fresh criteo runs. Spec STOP was triggered and debugged
(KAN grid placement; see Deviations) before the full sweep. Artifacts:
`runs/results/sweep_h3/{h3.csv, verdict.md, exploratory_verdict.md}`,
`runs/results/spec_h3/spec.csv`.

| dataset | baseline | full-KAN (confirmatory) | KAN-comp + corruption (exploratory) |
|---|---|---|---|
| amazon | 0.6161±0.0146 | 0.5911±0.0071 | 0.5891±0.0235 |
| criteo_subset | 0.7254±0.0005 | 0.6870±0.0036 | 0.7027±0.0027 |
| kddcup09 | 0.7518±0.0130 | 0.7229±0.0172 | **0.7594±0.0136 (win)** |
| kick | 0.7494±0.0058 | 0.6601±0.0041 | 0.7424±0.0044 |
| open_payments | 0.8089±0.0091 | 0.7953±0.0117 | **0.8096±0.0112 (win)** |

**Confirmatory H3: 0/5 → FAIL.** **Exploratory: 2/5 → FAIL** under its pre-declared
mirror criterion (wins on kddcup09 +0.8 pp and open_payments +0.1 pp; near-parity on
kick −0.7 pp; clear losses on amazon −2.7 pp and criteo −2.3 pp).

**Implication, stated plainly (pre-stated outcome map):** the pre-registered chain
H1→H3 is exhausted and the exploratory arm did not rescue it. The thesis becomes the
characterization / negative-result paper, whose spine is already in evidence: (1) the
H1 moat ablation — the monotone KAN spline warp significantly beats its param-matched
MLP warp control on high-cardinality code axes (incl. the open_payments MLP-warp
collapse, 0.532±0.064), yet (2) warp-family augmentation loses to plain corruption
(mean −3.31 pp; the InfoMin-style over-preservation mechanism story), and (3) at
honest model-level param parity, KAN encoder+head are at parity-to-worse vs MLP
(exploratory table) — the earlier component "validation" pattern is consistent with a
capacity effect, which is precisely what R1 exists to expose. Caveat for the write-up:
parity forces narrow KAN widths (h≈20–30) at G=3; that constraint is part of the
finding, not a bug.

## H4 — cardinality gradient
(pending)

## H5 — monotonicity
(pending)

## Failed attempts / contradictory evidence
(preserve here; do not rewrite history)
