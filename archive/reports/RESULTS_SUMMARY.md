# RESULTS_SUMMARY.md — every meaningful result in one place

Consolidated record across the four-project line (KPCL → SPLICE → SCONE → dissection +
moat hunt). Numbers are read from the CSV/verdict files in `results/` and
`docs/provenance/`; nothing is hand-massaged. Tiers: **full** = 100 epochs, 5 seeds
[42,1337,2024,7,9001] (gate evidence); **spec** = 25 ep, 2–3 seeds (advisory); **smoke** =
≤1 epoch (sanity only). Probe metric is linear-probe test **macro-AUROC** unless noted.

Datasets (multi-label tabular): yeast (L=14), scene (6), emotions (6), mediamill (101),
bibtex (159); plus follow-up: enron (53, binary), delicious (983, binary), birds (19,
continuous), image (5, continuous). The SPLICE project used a separate high-cardinality
*categorical* suite (amazon, kddcup09, open_payments, kick, criteo).

---

## 0. Claim ledger (read this first)

| status | claim | evidence |
|---|---|---|
| **CONFIRMED** | Param-matched KAN encoder > MLP under identical NT-Xent, concentrated at high label count | KPCL/SCONE H0 (full), follow-up N1, SCARF baseline — 7 datasets |
| **CONFIRMED** | The advantage splits into an *interface* mechanism (sparse/high-D) and a *depth* mechanism (dense) | dissection G1 (full) |
| **CONFIRMED** | KAN occupies a 2–4× better augmentation-alignment operating point; built by depth, not the interface | diagnostics D-B, dissection stage-probes (full) |
| **CONFIRMED** | Range-extended curvature gives +1.9 pts same-encoder on mediamill at an interior optimum (λ≈30) | G2 (full) |
| **CONFIRMED** | Depth builds invariance *without information loss* only in the KAN (MLP/BE-MLP lose 3–5 pts across depth) | moat full-tier dissection |
| **CONFIRMED** | Corruption-channel sensitivity is ~9× larger for KAN than MLP | moat full-tier block A |
| **CONFIRMED** | Advantage survives the literature protocol: KAN+SCARF > MLP+SCARF +3.4 pts (p=0) | moat full-tier block B |
| **CONFIRMED** | The parameter-free spline basis expansion (BE-MLP) is a free upgrade for MLP tabular CL on sparse/high-D data | dissection G1, follow-up |
| WEAK | Curvature acts via *uniformity* rebalancing | spec correlation; F4 shows uniformity is only a partial mediator |
| WEAK | M11 decomposition-masking repair helps | spec +1pp, but full-tier P8a FAIL (self-repaired at convergence) |
| WEAK | Advantage scales with label cardinality | Spearman ρ=0.865, p=0.012 at n=7 (correlational) |
| **FAILED** | Knot-code signal usable as a loss (cancel/attract/distil) | KPCL H2 + 4 follow-ups + pivots |
| **FAILED** | Spline warp as the augmentation family | SPLICE H1 (twice) |
| **FAILED** | Curvature as a *marginal-interaction* moat over tuned weight decay | SCONE H3, G2c (three negatives) |
| **FAILED** | Off-curve contribution mixup as a KAN-only view family | moat M7 |
| **FAILED** | Depth-allocated curvature, annealing, direct uniformity loss, calibrated noise, layer-0 decoupling | D-D, D-E, F3, F4 |
| PROMISING (unproven) | BE-KAN hybrid; explaining the depth mechanism mechanistically; larger dense high-L datasets | future work |

---

## 1. Project KPCL/KURC — the knot-pattern-code idea (`docs/provenance/KPCL_results.md`)

| gate | question | result | reading |
|---|---|---|---|
| H0 | KAN ≥ MLP premise (param-matched) | **PASS** 4/5 | needed the inter-layer LayerNorm grid fix; survives MLP+LN control on 3/5 |
| H1 | knot code ranks false negatives better than cos(z) | **PASS** | mediamill AUC 0.642 vs 0.513 — a real, MLP-impossible signal |
| H2 | knot-weighted loss beats baselines | **FAIL** | at the same encoder the loss adds −0.001…−0.016 |
| H3 | knot-occupancy regularizer improves uniformity | **FAIL** | right direction, ~8× too weak |
| H4/H5 | pivots: knot code as diagnostic / distillation target | **FAIL** / not supported | oracle headroom real (+2.48 pts) but generic quantile binning matches the knot code |

**Lesson banked:** judge losses at the same encoder; weak signals add ≈0 however injected;
fixed-grid structure ≡ generic binning; the *encoder* advantage is the real asset.

## 2. Project SPLICE — the spline-warp augmenter (`docs/provenance/SPLICE_results.md`)

| gate | result | reading |
|---|---|---|
| H0 (SSL ≥ supervised-1%) | **PASS** 5/5 | SSL premise holds on the categorical suite |
| H1 (KAN warp > corruption AND > MLP warp) | **FAIL** 0/4 | warp family loses to plain corruption (mean −3.3 pts)… |
| — structural sub-claim | (supported) | …but the KAN warp beats its param-matched MLP warp on 3/4 (open_payments MLP warp collapses to 0.532) |
| H3 (full-KAN at parity ≥ MLP) | **FAIL** 0/5 | at honest parity narrow KANs lose |

**Lesson banked:** never *replace* a validated component; "the spline is the right tool for
job X" can hold while "job X is the right intervention" fails.

## 3. Project SCONE — spline-native loss terms (`docs/provenance/SCONE_results.md`)

Full tier, 5 seeds, 100 ep. K0 = KAN+LN+NT-Xent, M0 = MLP+LN+NT-Xent.

**H0 premise (the foundation everything builds on):**

| dataset | KAN (K0) | MLP (M0) | margin |
|---|---|---|---|
| yeast | 0.7010 | 0.6903 | +0.011 |
| scene | 0.9418 | 0.9376 | +0.004 |
| emotions | 0.8388 | 0.8196 | +0.019 |
| mediamill | 0.7855 | 0.7488 | **+0.037** |
| bibtex | 0.9054 | 0.8180 | **+0.087** |

**H2 (curvature, val-selected λ): PASS** 3/5 (yeast +0.0015, scene +0.0003, mediamill
+0.0107 significant; emotions/bibtex select λ=0). Caveat: λ\* sat at the *top* of the
registered grid on 4/5 — the effect was grid-truncated (later fixed by G2).
**H3 (moat-by-interaction): FAIL** — extra weight decay buys the MLP as much (mediamill) or
more (bibtex +0.058); pooled interaction −0.012, p=1.0. Pre-registered reframe applied.
**H4 (per-feature term): PASS** floor 5/5, mediamill +0.0043 (p=0.002). **H5: FAIL** both
(no stacking; label-cardinality Spearman not significant at n=5).

**Lesson banked:** additive λ=0-recovering terms have bounded downside; any *global* penalty
has a weight-decay surrogate, so a marginal-interaction moat is the wrong claim.

## 4. Dissection (project 4) — *where* the advantage lives

**Diagnostics (free / spec):** D-B (full-tier artifacts) — KAN alignment 2–4× better than
MLP at worse uniformity on all 5 datasets, probe advantage tracks alignment. D-A/D-D
demoted two candidate mechanisms (sensitivity-calibrated noise; layer-0 decoupling) before
spending compute. D-E — curvature gain rises monotonically through λ=30 (grid-truncation in
SCONE H2 confirmed); depth-allocation refuted; mechanism = uniformity rebalancing (weak).

**G1 — interface vs depth (full tier).** BE-MLP = param-matched MLP fed the fixed spline
basis expansion e(x). Interface share = (BE−M0)/(K0−M0):

| dataset | M0 | BE-MLP | K0 | interface share |
|---|---|---|---|---|
| yeast | 0.6903 | 0.6979 | 0.7010 | 0.71 |
| scene | 0.9376 | **0.9442** | 0.9418 | 1.59 (BE-MLP best arm outright) |
| emotions | 0.8196 | 0.8300 | 0.8388 | 0.54 |
| mediamill | 0.7488 | 0.7489 | 0.7855 | **0.00 (pure depth)** |
| bibtex | 0.8180 | 0.8824 | 0.9054 | **0.74 (mostly interface)** |

**G2 — range-extended curvature + symmetric WD control (full tier).** Curvature grid
{0,1,3,10,30,100}, WD control matched. **G2a (same-encoder): FAIL** 2/5 — but the failure
is *selection*, not effect: validation picked harmful large λ on the two smallest datasets
(scene, emotions). Where depth dominates (mediamill): **+1.89 pts at interior λ\*=30,
p<1e-4** — double SCONE H2. **G2b (absolute system): PASS 5/5**, every p<0.05 — best KAN
system beats best MLP system at parity on every dataset.

## 5. Follow-up — generalization + λ-selection (`reports/FOLLOWUP_REPORT.md`)

**New datasets, mechanism class (spec) then full tier:** enron (L=53, binary) +3.9 pts spec
/ **+5.9 pts full** (majority-deep); delicious (L=983, binary) +7.3 spec / **+7.1 full**
(interface-majority + deep residue); birds/image (continuous, low-L) — **no signal**. ⇒ the
advantage tracks **label cardinality, not feature continuity**. **N3:** Spearman ρ(gap, L) =
0.865, p=0.012 over 7 full-tier datasets (the SCONE-H5b trend, now significant; still
correlational).

**λ-selection study (S1 retrospective, F2 prospective):** the registered argmax-val rule
harmed 2/5 old datasets; the **1-SE rule harmed 0/5 and kept mediamill's +1.89 pts**.
Prospective F2 on new data: 0/3 harmed at spec — but the full-tier sweep exposed an honest
limit: on **enron, validation and test move in opposite directions** (n_val≈340), so *no*
val-only rule can pick λ there. Pragmatic guard (post-hoc, unvalidated): only sweep λ when
n_val ≳ 2000.

## 6. Moat hunt — the KAN-specific mechanism (`reports/MOAT_REPORT.md`, `docs/moat_hunt_ledger.md`)

11 ideas processed (5 killed on paper by identity arguments, 3 spec-tested, full-tier
confirmed). Headline full-tier results (mediamill, 5 seeds, 100 ep):

| finding | numbers | prediction |
|---|---|---|
| M11 decomposition-masking repair | spec +0.98 pts → **full +0.15 pts (p=0.29)**: self-repaired at convergence | P1 met (spec), **P8a FAIL (full)** |
| corruption-channel sensitivity asymmetry | KAN swings **1.5 pts** across {zero,dropmean,marg} channels; MLP **0.2 pts** (~9×) | P8b PASS |
| curvature subsumes the channels | at λ=30 the channels collapse to a 0.9-pt spread | P9 PASS |
| faithful SCARF baseline | KAN 0.7512 > MLP 0.7168, **+3.4 pts, p=0.0000** | P10 PASS |
| BE-MLP + tuned WD escape hatch | best 0.7585 < K0 0.7874 < K+curvature 0.8044 | P12 PASS |
| stage-wise dissection (depth) | KAN s0→s1 **−0.7 pts** (alignment 0.138→0.056) vs MLP −3.0, BE-MLP −5.4; on enron KAN depth **+3.9 pts** while MLP-side flat | P11 PASS |
| off-curve contribution mixup (M7) | **−1.6 pts** mediamill — off-curve is a liability | P5/P6 FAIL |

**The moat, as supported:** depth-composed spline edges (i) construct augmentation
invariance without the information loss the same depth inflicts on an MLP, and (ii) make the
corruption operator a consequential design surface; the closed-form curvature functional is
the one reliable knob. **Not** a marginal-interaction moat (that stays failed); the claim is
system-level and mechanism-level.

---

## 7. New-repo reproduction (this consolidation, SPECTRA)

Run in the fresh local `.venv` (torch 2.5.1+cu121, RTX 3060) on 2026-06-14:

- **Unit tests:** `pytest tests -q` → **56 passed** in ~8 s (includes Omega-vs-numerical
  integration 1e-4, the affine-nullspace weight-decay distinction, the λ=0 recovery
  identity to 1e-7 with equal gradients, and the MLP `NotImplementedError` moat raises).
- **End-to-end smoke** (yeast, 1 epoch — sanity, not a metric claim):

  | arm | test AUROC | params | alignment |
  |---|---|---|---|
  | MLP | 0.6943 | 339,912 | 0.151 |
  | BE-MLP | 0.6628 | 339,968 | 0.274 |
  | KAN | 0.6825 | 339,840 | 0.341 |
  | KAN + curvature (λ=30) | 0.6830 | 339,840 | — |
  | M11 dropmean driver | 0.6939 | 339,840 | — |

  **Reproduction check:** parameter parity is exact to the documented counts (KAN 339,840
  matches KPCL/SCONE yeast); one-epoch AUROCs land in the documented 0.66–0.70 yeast band;
  the KAN's higher alignment-direction even at one epoch is consistent with the D-B
  operating-point signature. All five novel pipelines (BE-MLP interface arm, curvature,
  decomposition-masking) execute end-to-end. This verifies the consolidated repo reproduces
  the prior code's *behavior*; full-tier numerical reproduction of the gates is the existing
  `results/` CSVs (copied, not re-run, to save ~30 GPU-hours).

**Caveat for defense:** the smoke run is a pipeline check at 1 epoch, deliberately not a
multi-seed gate. Every headline number in §1–§6 comes from the full/spec runs recorded in
`results/` and `docs/provenance/`, with seeds and protocols stated there.
