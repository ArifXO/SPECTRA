# KPCL / KURC — Results & Hypothesis Report

A living, analytical record of every experiment and **what it says about the thesis
hypotheses**. Rewritten/extended after each run. All numbers are read directly from
`runs/results/.../*.csv` — reported as-is, not massaged.

Last updated: **2026-06-10**, through PIVOT Stage 6 (**H4 FAIL** §11; **H5 PASS** §12 but the
**A1 KD sweep is NOT SUPPORTED** §13 — generic binning beats the knot code). Both pivot lanes
exhausted → ship the characterization paper on `main`. Earlier: H2/H3 FAIL; four diagnostics +
KPAC/oracle pin the KPCL cause to **signal quality**.
Compute: **RTX 3060 (cu128)** from H1 onward; H0 on CPU. git initialized (commit hashes in R8
`git_info.txt`). Pivot work lives on branch `feature/structural-collapse`; `main` holds the clean
characterization paper.

---

## 1. The thesis, in one paragraph

A KAN encoder built on cubic B-splines produces, for each input, a discrete **knot-pattern
code `S(x)`** — *which spline interval each feature falls into*. The claim is that the Jaccard
similarity of these codes, `w_ik`, detects **false negatives** (samples that share labels but
are treated as negatives in contrastive learning) **better than the embedding `cos(z)` can**,
because `S(x)` is a quantile structure an MLP cannot produce. **KPCL** uses `w_ik` to cancel
those false negatives; **KURC** is a safer fallback that regularizes knot-occupancy entropy to
prevent spline collapse. Six pre-registered gates decide the story: **H0–H3** (original methods)
and the two **pivot** gates **H4** (B1 diagnostic) and **H5** (A1 distillation); see §11–§12.

| Gate | Hypothesis | Status | One-line reading |
|---|---|---|---|
| **H0** | KAN-InfoNCE ≥ MLP-InfoNCE on ≥3/5 (param-matched) | ✅ **PASS** (4/5; 3/5 vs MLP+LN) | Premise holds, but **cardinality-dependent** |
| **H1** | knot-Jaccard ranks FNs better than `cos(z)` on ≥1 of {yeast, mediamill} | ✅ **PASS** (mediamill, decisive) | **The MLP-impossible signal is real** — on many-label data |
| **H2** | KPCL beats InfoNCE +1.5 & DCL +0.5 macro-AUROC (≥3/4 sig) | ❌ **FAIL** | KPCL-the-loss adds **~0**; loses to MLP-DCL |
| **H3** | KURC ≥ InfoNCE AUROC & uniformity +0.1 nats | ❌ **FAIL** | Regularizer right-direction but **~8× too weak** at λ=0.1 |
| **H4** *(pivot B1)* | layer-0 S(x)-coverage carries health signal distinct from z-rank | ❌ **FAIL** (§11) | Coverage is training-invariant + **degenerate**; **B1 falsified** |
| **H5** *(pivot A1)* | oracle ΔAUROC from true S(x) ≥ +1.0 pp & z→S not a tautology | ✅ **PASS** (§12) | Oracle ceiling **+2.48 pp**, but the built **KD sweep loses to generic binning (§13)** → A1 not supported |

**Bottom line (final for the proposed methods):** the *premise* (H0: KANs match MLPs) and the
*novel signal* (H1: the knot code ranks false negatives, +0.13 AUC over `cos(z)` on mediamill)
both **hold**. But **neither proposed method clears its gate (H2, H3 both FAIL)**. The decisive
same-encoder reference shows **the KPCL false-negative-cancellation loss adds nothing downstream**
(`kan_kpcl − kan_infonce` ≈ −0.001 to −0.016 on every dataset); the only real value is the **KAN
encoder** on high-cardinality data — and even that is **beaten by a plain MLP + DCL** on the
showcase datasets. So: the knot signal is *real but not downstream-useful as a loss*, and KURC is
a *valid-but-weak* regularizer. Honest, somewhat negative result for the methods; positive for the
encoder premise and the existence of the signal.
The open risk is whether that signal **translates into a broad downstream win (H2)**, because
every result so far says the KAN/knot advantage **lives on high-label-cardinality datasets and
is absent on low-cardinality ones**.

**Pivot bottom line (current spine).** After the characterization result, two additive lanes were
pre-registered (`SCKD_Implementation_Playbook.md`): **B1** (S(x) as a collapse *diagnostic*, gate
H4) and **A1** (distil S(x) into the representation, gate H5). **H4 FAILED** — layer-0 S(x)-coverage
is a fixed-grid quantile of the input, so it is training-invariant and degenerate, and it never
flagged the real H0 collapse (§11) → B1 is demoted to a descriptive appendix. **H5 PASSED** — the
*true* S(x) handed to the probe buys **+2.48 ± 0.33 pp** macro-AUROC on mediamill and `z` does not
already encode it (§12) → A1 looked promising. **But the Stage 6 KD sweep with controls FAILED
(§13):** on mediamill the *generic raw-quantile-bin* control **beats** the real knot code
(0.7198 > 0.7146), and on bibtex `kd_real` does not beat shuffled-S. The H5 headroom was real but
**not specific to S(x)** — any structured binning of the input achieves it. **Both pivot lanes are
now exhausted → ship the characterization paper on `main`** (H0+H1 + four nulls + the encoder×loss
interaction), the untouched fallback that held throughout.

---

## 2. Dataset characterization — sets up everything (Stage 1)

`runs/results/prevalence/prevalence.csv`. FN-rate@256 = fraction of random in-batch pairs that
share ≥1 label (how often a naive "negative" is actually a false negative).

| dataset | n_train | n_feat | **n_labels** | cardinality | FN-rate@256 | arm |
|---|---|---|---|---|---|---|
| yeast | 1675 | 103 | 14 | 4.27 | **0.795** | high-FN |
| scene | 1681 | 294 | 6 | 1.08 | 0.194 | high-FN |
| emotions | 406 | 72 | 6 | 1.90 | 0.485 | high-FN |
| mediamill | 30734 | 120 | **101** | 4.40 | 0.716 | high-FN |
| bibtex | 5133 | 1836 | **159** | 2.41 | 0.058 | low-FN |

**Why this matters / first non-obvious finding:** the FN-*rate* (how many false negatives exist)
turns out **not** to predict whether the knot code can *detect* them. yeast has the **highest**
FN-rate (0.795) yet **zero** knot signal (H1); mediamill (0.716) has a **strong** signal. The
discriminating variable is **label cardinality** (n_labels: yeast 14 vs mediamill 101), not FN
prevalence. Keep this in mind — it recurs in every gate.

---

## 3. Fair-comparison guarantee — R1 parameter parity (Stage 2)

`param_count.txt`. MLP hidden width auto-matched per dataset; every pair within **≤0.17%**.

| dataset | KAN params | MLP params | ratio |
|---|---|---|---|
| yeast | 339,840 | 339,256 | 0.17% |
| scene | 559,872 | 560,564 | 0.12% |
| emotions | 304,128 | 304,439 | 0.10% |
| mediamill | 359,424 | 359,864 | 0.12% |
| bibtex | 2,336,256 | 2,335,663 | 0.03% |

Every KAN-vs-MLP claim below is budget-fair (a KAN win is not a capacity win). The LayerNorm
added during the H0 fix is parameter-free, so parity is unchanged.

---

## 4. GATE H0 — does a KAN even match a param-matched MLP? (premise)

**Hypothesis H0:** under plain InfoNCE, a KAN encoder ≥ a parameter-matched MLP encoder on
≥3/5 datasets (macro-AUROC, linear probe). If H0 fails, the KAN premise is dead.

### 4.1 First attempt — **FAIL (2/5)**
3 seeds, 25 epochs, train≤4000. `runs/results/spec_h0/h0_verdict.md`.

| dataset | KAN | MLP | Δ (KAN−MLP) |
|---|---|---|---|
| yeast | 0.6813 | 0.7242 | −0.0429 |
| scene | 0.9338 | 0.9402 | −0.0064 |
| emotions | 0.8253 | 0.8275 | −0.0022 |
| mediamill | 0.7095 | 0.5973 | **+0.1122** |
| bibtex | 0.8811 | 0.7839 | **+0.0972** |

KAN won only mediamill + bibtex → 2/5 → **FAIL**. But the *pattern* (KAN wins exactly the two
many-label sets) was suspicious enough to check for a bug before declaring the premise dead.

### 4.2 Diagnostic — the KAN was partly crippled
`runs/results/spec_h0/gridrange_diag.csv`. The KAN's layer-2 spline inputs were leaving the
grid range, so the spline path saturated and the KAN collapsed onto its plain SiLU base path
(i.e., behaved like an MLP). Coverage = partition-of-unity sum (≈1 healthy, →0 dead):

| dataset | L2 out-of-grid | L2 coverage | L2 spline share | (before → after fix) |
|---|---|---|---|---|
| yeast | 3% → 4% | 0.998 → 0.999 | 0.69 → 0.72 | healthy already |
| emotions | 2% → 5% | 0.999 → 0.998 | 0.74 → 0.73 | healthy already |
| scene | **28% → 4%** | 0.901 → 0.999 | 0.47 → 0.74 | partly saturated |
| mediamill | 14% → 4% | 0.972 → 0.996 | 0.56 → 0.71 | partly saturated |
| bibtex | **99% → 4%** | **0.016 → 0.988** | **0.03 → 0.76** | **fully dead** |

**Key insight:** the failure was **not** uniformly a bug. yeast and emotions were already
healthy and *still* lost — that loss is genuine. But bibtex's "win" was an illusion (its spline
path contributed 3% — the KAN was an MLP-in-disguise there), and scene/mediamill were partly
handicapped. Fix = parameter-free inter-layer + pre-head `LayerNorm` to keep spline inputs in
range (motivated by Explainer §2; applied uniformly; **not** tuned to flip a result).

### 4.3 Re-gate with the fixed KAN + a decisive control — **PASS**
Three arms: KAN+LN, plain MLP, and **MLP+LN** (the MLP given the *same* normalization, to test
whether the KAN's edge is real structure or just a normalization freebie).
`runs/results/spec_h0/h0_regate_verdict.md`.

| dataset | KAN+LN | MLP | MLP+LN | KAN−MLP | **KAN−(MLP+LN)** |
|---|---|---|---|---|---|
| yeast | 0.6956 | 0.7242 | 0.7157 | −0.0285 | −0.0201 |
| scene | 0.9413 | 0.9402 | 0.9469 | +0.0012 | −0.0056 |
| emotions | 0.8316 | 0.8275 | 0.8198 | +0.0041 | **+0.0118** |
| mediamill | 0.7156 | 0.5973 | 0.6886 | +0.1183 | **+0.0270** |
| bibtex | 0.8722 | 0.7839 | 0.8226 | +0.0883 | **+0.0495** |

- **(A) KAN ≥ MLP on 4/5 → PASS** (was 2/5 — the grid fix was the whole difference).
- **(B) KAN ≥ MLP+LN on 3/5 → PASS** (the harder, decisive control).

**Does this validate H0? Yes — and the control makes it a strong validation.** The KAN's edge
**survives giving the MLP the same LayerNorm** on emotions, mediamill, and bibtex, so it is
**structural**, not a normalization artifact. Two honest caveats: (i) scene's win disappears
once the MLP gets LN (it was a norm effect); (ii) yeast loses outright in both arms. The
advantage is **concentrated on high-label-cardinality data** — the same thread as §2.

---

## 5. Baseline losses — sanity table (Stage 4)

1-seed yeast, KAN, `runs/results/baseline_yeast/baseline.csv`. Establishes the comparators
before KPCL (rule R2: baselines green and probed first).

| loss | macro-AUROC | mAP |
|---|---|---|
| InfoNCE | 0.6923 | 0.4843 |
| DCL | 0.6784 | 0.4656 |
| SupCon | 0.6779 | 0.4615 |

On yeast, plain InfoNCE is already best; DCL/SupCon don't help. (Yeast is low-cardinality, so
this is unsurprising in hindsight.)

---

## 6. GATE H1 — the decisive test: is the knot signal real? (KPCL go/no-go)

**Hypothesis H1:** on ≥1 of {yeast, mediamill}, the knot-Jaccard `w_ik` ranks true semantic
neighbours (label-Jaccard ≥ 0.5 — the false negatives) above disjoint-label pairs **better than
`cos(z)`**, by AUC ≥ 0.55 *and* ≥ `cos` + 0.05, paired-bootstrap p < 0.05 over 5 seeds. This is
**the experiment the whole thesis rests on** — it directly measures the novel claim.

KAN+InfoNCE @ **100 epochs**, 5 seeds. `runs/results/spec_h1/h1.csv`.

| dataset | AUC_cos | AUC_knot | knot − cos | bootstrap p | ≥0.55? | +0.05? | p<0.05? | **PASS** |
|---|---|---|---|---|---|---|---|---|
| yeast | 0.5305 ± 0.0035 | 0.5340 ± 0.0052 | +0.0035 | 0.137 | ✗ | ✗ | ✗ | no |
| mediamill | 0.5132 ± 0.0052 | **0.6419 ± 0.0015** | **+0.1286** | **0.000** | ✓ | ✓ | ✓ | **YES** |

Per-seed mediamill knot AUC: 0.644 / 0.639 / 0.643 / 0.641 / 0.643 (tight), on ~1.1M positive
pairs/seed — this is not noise.

**Does this validate the hypothesis? YES, decisively, on mediamill — this is the headline
positive result of the project so far.** The knot code ranks false negatives at **0.64 AUC
while `cos(z)` sits at chance (0.51)** — a **+0.13** gap that the continuous embedding simply
cannot produce. That is direct evidence for the central, "MLP-impossible" claim: the discrete
spline-interval structure carries label-relevant information the embedding geometry does not.

**But read the yeast column honestly:** on yeast the knot code is **at chance** (0.534 vs
0.531) — *no* signal, despite yeast having the **highest** FN-rate (0.795). So the signal is
**not** a function of how many false negatives exist; it is a function of **label cardinality /
structure** (mediamill 101 labels vs yeast 14). The gate only requires ≥1 dataset, so H1
**passes** — but the concentration is the key scientific finding and the central risk going
forward.

---

## 7. KPCL — the method, 1-seed yeast (Stage 7)

`runs/results/kpcl_yeast/kpcl.csv`. γ (FN-cancellation exponent) swept {1,2,4}.

| method | macro-AUROC |
|---|---|
| InfoNCE | 0.6923 |
| **kpcl_g2** | **0.6921** |
| kpcl_g1 | 0.6918 |
| kpcl_g4 | 0.6896 |
| DCL | 0.6784 |
| SupCon | 0.6779 |

Best-KPCL margin over DCL = **+0.0137**. **Interpretation — exactly what H1 predicted:** yeast
has no knot signal, so `w_ik` is uninformative, and KPCL correctly **falls back to InfoNCE
behaviour** (0.6921 ≈ 0.6923) — it neither helps nor hurts. γ=2 is the default (γ=4
over-cancels slightly when the weights are noise). The +0.0137 over DCL is real but driven by
DCL being weak on yeast, **not** by FN cancellation. **This is a sanity check, not evidence for
KPCL.** The genuine KPCL test is H2 on the many-label datasets.

---

## 8. KURC — the fallback regularizer, 1-seed yeast (Stage 8)

`runs/results/kurc_yeast/kurc.csv`, λ_occ = 0.1. (Design note: `q` is the **soft, differentiable**
knot-occupancy — a detached `q` would make the entropy a no-op; this was a deliberate decision.)

| method | macro-AUROC | uniformity (↓ = more uniform) | eff-rank |
|---|---|---|---|
| InfoNCE | 0.6923 | −3.5468 | 49.5 |
| KURC | 0.6917 | **−3.5614** | **50.4** |

ΔAUROC = −0.0006 (equal), **Δuniformity = −0.0146 nats** (more uniform), **eff-rank +0.9** (less
spline collapse). **Interpretation:** the regularizer is genuinely **active** — it moves both
the geometry (uniformity) and the anti-collapse metric (effective rank) in the intended
direction without hurting accuracy. But at λ=0.1 the effect is **well below H3's +0.1-nat
target**. This is expected on a low-cardinality set and at a conservative λ; the H3 verdict is
the sweep's job, likely with a larger λ_occ. **Not** tuned on yeast to chase H3.

---

## 9. GATES H2 / H3 — the full sweep (Stage 9): **both FAIL**

8 methods × 5 datasets × 5 seeds, 50 epochs, GPU. Baselines = **MLP+LayerNorm** (architecture-
matched to the KAN's LN); KPCL/KURC = KAN; `kan_infonce` added as the **same-encoder reference**.
`runs/results/sweep/{sweep_tables.csv, verdict.md}` + full R8 per-run artifacts.

### 9.1 H2 — KPCL vs the baselines (macro-AUROC, mean over 5 seeds)

| dataset | **kan_kpcl** | mlp_infonce | mlp_dcl | mlp_supcon | mlp_cosfn | kan_infonce |
|---|---|---|---|---|---|---|
| yeast | 0.7016 | 0.7124 | 0.7109 | 0.6989 | 0.7083 | 0.7032 |
| scene | 0.9399 | 0.9486 | 0.9424 | 0.9543 | 0.9484 | 0.9415 |
| emotions | 0.8277 | 0.8162 | 0.8139 | 0.8075 | 0.8220 | 0.8282 |
| mediamill | 0.7040 | 0.6255 | **0.7354** | **0.7323** | 0.6322 | 0.7057 |

- KPCL − MLP-InfoNCE: mean **+0.0176** (clears +0.015) — but only emotions(+0.012*) and
  mediamill(+0.079*) are significant; yeast(−0.011) and scene(−0.009) are losses → **2/4 sig**.
- KPCL − MLP-DCL: mean **−0.0073** (needs +0.005) — **DCL wins** (mediamill DCL 0.735 ≫ KPCL 0.704).
- **VERDICT: H2 FAIL** (fails the DCL margin and the ≥3/4-significant clause).

### 9.2 Why — the decisive same-encoder decomposition

The "KPCL vs MLP-InfoNCE" comparison conflates **encoder** with **loss**. Splitting them with
`kan_infonce`:

| effect | comparison | yeast | scene | emotions | mediamill | reading |
|---|---|---|---|---|---|---|
| **KPCL loss** | kan_kpcl − kan_infonce | −0.0016 | −0.0016 | −0.0005 | −0.0017 | **adds ~0 everywhere** |
| **KAN encoder** | kan_infonce − mlp_infonce | −0.009 | −0.007 | +0.012 | **+0.080** | the only real effect |

So the entire mediamill "KPCL win" (+0.079 vs MLP-InfoNCE) is the **KAN encoder** (+0.080); the
**FN-cancellation loss contributes −0.0017**. **The H1 knot signal does not translate into a
downstream KPCL gain.** Worse: where KPCL was supposed to win (mediamill, bibtex), a plain
**MLP+DCL beats it outright** (mediamill 0.735 vs 0.704; bibtex 0.895 vs 0.864). The decisive
control confirms the same story: KPCL − cosFN on mediamill is +0.072, but `kan_infonce − cosfn`
is already +0.074 — i.e. encoder, not signal.

> **Tested and RULED OUT — it is not augmentation noise (Stage 9b).** Hypothesis: maybe `w_ik`
> computed on *augmented* inputs is too noisy vs the clean-input H1 signal. So I added a
> `clean_weights` path (compute `w_ik` on the un-augmented batch — the exact 0.64-AUC signal H1
> measured, which depends only on input intervals, not trained weights) and re-ran KAN:
> `kan_infonce` vs `kpcl(aug)` vs `kpcl(clean)`, 4 datasets × 5 seeds (`runs/results/clean_wik/`).
> **Clean ≡ augmented** to 4 decimals (mediamill: both 0.7040; clean−aug ≈ −0.0000 everywhere),
> and both sit −0.0012 to −0.0017 *below* `kan_infonce`. So the FN-cancellation **loss mechanism**
> itself does not convert the (real, H1-validated) knot signal into linear-probe macro-AUROC
> gains — the signal source/noise was never the bottleneck. A modest 0.64-AUC weight cancels true
> negatives about as often as false ones, and/or the gain isn't visible to a linear probe.
>
> **Second lead also RULED OUT — not a linear-probe artifact (Stage 9c).** Maybe KPCL improves
> *local neighbourhoods* (which a linear probe reads poorly) — so I re-evaluated the same KAN
> embeddings with **kNN** (k=20, multi-label) alongside the linear probe, InfoNCE vs KPCL, 4
> datasets × 5 seeds (`runs/results/knn_probe/`). **KPCL − InfoNCE on kNN = +0.0005 mean** (yeast
> +0.003 p=0.08, scene/emotions ~0, **mediamill −0.002**) — no dataset significant, and the
> signal dataset goes the *wrong* way. So KPCL does not improve the representation by a linear
> *or* a local-neighbourhood measure.
>
> **Third lead also RULED OUT — not the readout layer either (Stage 9.5).** A 4-way ablation on
> mediamill (`wik_source` ∈ {enc,head}×{aug,clean}, 5 seeds, `runs/results/kpcl_clean/`) fully
> disentangled input from readout: enc_aug 0.7040 ≡ enc_clean 0.7040 (input irrelevant, encoder);
> head_aug 0.6989 vs head_clean 0.6981 (input irrelevant, head, p=0.78); and the forward-consistent
> **head** readout is *slightly worse* than the encoder (−0.006), not better. head_clean−InfoNCE =
> −0.0076 (p=1.0). So neither a clean input nor the head readout recovers a gain.
>
> **Conclusion (all "fixable" explanations exhausted).** Across four follow-ups the failure is
> intrinsic to the FN-cancellation **loss mechanism** — not the signal source / augmentation (9b,
> 9.5), not the readout layer encoder-vs-head (9.5), and not the evaluation metric (9c). A
> real-but-modest 0.64-AUC weight does not convert into a better representation, whether used to
> down-weight negatives (KPCL) or to ATTRACT neighbours (KPAC, Stage 9.6).
>
> **The oracle pins the cause to SIGNAL QUALITY (Stage 9.6).** KPAC (`L_InfoNCE + α·weighted
> attraction`, mediamill, 5 seeds, `runs/results/kpac/`): best knot-KPAC = 0.7062 (Δ=+0.0005,
> p=0.26, ≈0). But the **oracle** — same loss with the *true* label-Jaccard≥0.5 weight — gives
> **0.7191 (Δ=+0.0135)**, a real gain. So the attraction mechanism works AND mediamill *has*
> neighbour-attraction headroom (correcting the "no headroom" guess) — yet the knot weight closes
> only **4%** of that gap. The bottleneck is the **0.64-AUC signal quality**: a perfect neighbour
> signal buys +1.35 AUROC, the knot signal ~0, as canceller or attractor. (cos-attraction control
> on an MLP = −0.057, the embedding proxy degenerates; knots beat cos, both ≪ oracle.)

### 9.3 H3 — KURC (macro-AUROC + uniformity)

KURC ≥ InfoNCE on AUROC (mean ΔAUROC +0.016 vs MLP-InfoNCE; ~0 vs same-encoder kan_infonce), but
**uniformity is not improved by 0.1 nats**. At matched encoder (kurc − kan_infonce): Δuniformity
≈ **−0.013 nats** (right direction, ~8× short of −0.1) and Δeff-rank **+0.4…+1.4** (anti-collapse
works, weakly). **VERDICT: H3 FAIL** — magnitude, not direction; would need a much larger λ_occ
than the 0.1 used (untested; raising λ to pass would be tuning-to-the-gate).

### 9.4 bibtex (reported-only, low-FN stress test)
MLP-DCL 0.895 > kan_infonce 0.879 > kan_kurc 0.873 > kan_kpcl 0.864 > MLP-InfoNCE 0.754. KPCL is
*below* plain KAN-InfoNCE here — consistent with "no FN signal on low-FN data."

---

## 9.5 — Why does KPCL fail? Four follow-up diagnostics (all rule out the obvious causes)

After H2 failed, the same-encoder reference already showed KPCL-the-loss adds ≈0 (`kan_kpcl −
kan_infonce` ≈ −0.0016 on every dataset). Four controlled follow-ups eliminate every "fixable"
explanation:

| # | Hypothesis: KPCL fails because… | Test | Result |
|---|---|---|---|
| 9b | …`w_ik` is computed on *augmented* inputs (noisy) | clean vs augmented encoder code, 4 ds × 5 seeds (`clean_wik/`) | clean ≡ aug ≡ InfoNCE — **ruled out** |
| 9c | …the gain is invisible to a *linear* probe | re-evaluate with **kNN**, 4 ds × 5 seeds (`knn_probe/`) | ΔkNN = +0.0005, none sig — **ruled out** |
| 9.5 | …wrong input *or* readout layer | **4-way** {enc,head}×{aug,clean}, mediamill, 5 seeds (`kpcl_clean/`) | input irrelevant; head slightly *worse* — **ruled out** |
| 9.6 | …the loss *direction* (cancel vs attract) | KPAC + **oracle** (below) | mechanism works, knot signal too weak — **ruled out** |

**9.5 four-way (mediamill, macro-AUROC):** `enc_aug` 0.7040 ≡ `enc_clean` 0.7040; `head_aug`
0.6989 vs `head_clean` 0.6981 (Δ −0.0008, p=0.78); `head_clean − InfoNCE` = −0.0076 (p=1.0). The
clean knot code (the exact H1 signal, input-only, weight-independent) changes nothing; the
forward-consistent head readout is *slightly worse* than the encoder. `enc_aug` reproduces the
sweep's `kan_kpcl` (0.704), so the new flag is a faithful regression.

## 9.6 — KPAC: attract neighbours instead of cancelling negatives — and the oracle

The opposite use of the knot weight: `L = L_InfoNCE + α·(weighted attraction of high-`w_ik`
pairs)`. The key addition is an **oracle** arm — the same loss with the *true* label-Jaccard≥0.5
weight — which measures how much a *perfect* neighbour signal would buy. mediamill, 5 seeds,
`runs/results/kpac/`:

| method | macro-AUROC | Δ vs InfoNCE |
|---|---|---|
| kan_infonce | 0.7057 | — |
| best knot-KPAC (α0.1,β2) | 0.7062 | +0.0005 (p=0.26) |
| **oracle** (true labels) | **0.7191** | **+0.0135** |
| mlp cos-attraction (control) | 0.6488 | −0.057 |

**This is the decisive disambiguation.** The oracle (+0.0135) proves (a) the attraction mechanism
*works* and (b) mediamill *has* neighbour-attraction headroom — yet knot-KPAC closes only **4%** of
that gap. So the bottleneck is neither the mechanism, the task, the augmentation, the readout, nor
the metric: it is the **0.64-AUC signal quality**. A perfect neighbour signal is worth +1.35
AUROC; the knot signal is worth ≈0, *whether used to cancel negatives (KPCL) or attract positives
(KPAC)*. The cos-attraction control degenerates (−0.057), so knots still beat the embedding proxy
— both far below the oracle.

---

## 9.7 — DCL/SupCon on the KAN encoder: does the surprise MLP+DCL win transfer?

MLP+DCL was the surprise high-cardinality winner; the KAN encoder is the real verified asset; the
combination was never run. Same existing losses × the KAN encoder (no new loss code), mediamill +
bibtex, 5 seeds. `mlp_*` re-cited per-seed from the committed sweep R8 (regression Δ=0.0000).
`runs/results/kan_dcl/`.

| dataset | kan_infonce | kan_dcl | kan_supcon | mlp_dcl | mlp_supcon |
|---|---|---|---|---|---|
| mediamill | 0.7057 | 0.6924 | 0.7126 | **0.7354** | 0.7323 |
| bibtex | 0.8794 | 0.8486 | **0.8953** | 0.8946 | 0.8423 |

Pre-registered contrasts:
1. **Encoder effect under DCL** (`kan_dcl − mlp_dcl`): **−0.043 / −0.046** (p=1.0) — the KAN edge
   does **not** survive DCL.
2. **Loss effect on KAN** (`kan_dcl − kan_infonce`): **−0.013 / −0.031** — **DCL actively *hurts*
   the KAN encoder**, the opposite of its large MLP gain. The debiasing doesn't transfer to the
   KAN representation.
3. **Headline best-kan vs best-mlp:** mediamill loses (0.7126 < 0.7354); bibtex `kan_supcon`
   0.8953 is technically the overall best, but edges `mlp_dcl` 0.8946 by only **+0.0007** (≪ seed
   std ~0.003 → noise).

**VERDICT: NOT POSITIVE** (`kan_dcl > mlp_dcl` on both — *not met*). New wrinkle the rule didn't
anticipate: **SupCon *helps* the KAN encoder** (+0.007/+0.016 over kan_infonce), unlike DCL — but
`kan_supcon` only ties MLP+DCL on bibtex (within noise) and loses mediamill. **No encoder×loss
combination cleanly wins high-cardinality → this is a characterization result, not a SOTA method.**

---

## 10. Extra findings worth recording

- **The methods don't pay off; the encoder (partly) does.** The single biggest result of the
  sweep: KPCL-the-loss and KURC-the-regularizer add ≈0 at matched encoder. The thesis's headline
  mechanisms do not improve downstream performance at these settings. What *does* help is the KAN
  **encoder** on high-cardinality data — and even that loses to MLP+DCL on mediamill/bibtex.
- **MLP+DCL is the surprise winner on many-label data** (mediamill 0.735, bibtex 0.895) — but the
  combination is loss-specific (Stage 9.7): running the *same* losses on the KAN encoder,
  **DCL HURTS the KAN** (kan_dcl − kan_infonce = −0.013/−0.031; opposite of its MLP gain), so the
  encoder edge does not survive DCL (kan_dcl < mlp_dcl on both). **SupCon HELPS the KAN**
  (+0.007/+0.016) and `kan_supcon` is the overall best on bibtex (0.8953) — but it edges mlp_dcl
  (0.8946) by only +0.0007 (≪ std), and loses mediamill. So no encoder×loss combo cleanly wins
  high-cardinality → this is a **characterization** result, not a SOTA method. (`runs/results/kan_dcl/`)
- **Cardinality is the master variable.** The KAN/knot advantage scales with `n_labels`: none on
  yeast(14)/scene(6)/emotions(6), strong on mediamill(101)/bibtex(159).
- **FN-rate ≠ FN-detectability.** yeast has the most false negatives yet they are undetectable
  by the knot code; mediamill's are highly detectable. The thesis should not claim "high-FN
  datasets benefit" — it should claim "high-label-cardinality datasets benefit."
- **bibtex's H0 win is base-path, not spline.** Before the fix, bibtex's spline path contributed
  3%; the KAN was effectively an MLP there and still won. So bibtex is weak *evidence for the
  KAN-spline premise* even though it passes H0 — don't lean on it in the KAN argument.
- **knot-Jaccard ≡ smoothed knot weight (rank-equivalent).** In H1 both gave identical AUC every
  seed. Not a bug: in the in-grid regime, Jaccard = (4F − L1)/(4F + L1) is a monotone transform
  of the L1 the smoothed weight uses, so they rank pairs identically. Either readout works.
- **The grid-range fix was the pivot of the whole project.** It turned H0 from FAIL(2/5) to
  PASS(4/5) by un-crippling the KAN's splines — and it was a genuine defect fix (Explainer §2),
  verified by the diagnostic, not a result-driven tweak. Without it, there would be no project.
- **Two methodological flags for the write-up:** the original no-norm H0 FAIL stands on record
  (`h0_verdict.md`) and should be disclosed; and the H1 encoders were retrained at 100 epochs
  (H0's 25-epoch models weren't persisted). Both are logged in `Deviations_claude_code.md`.

---

## 11. PIVOT — B1 Structural-Collapse Diagnostic: GATE H4 FAIL (B1 falsified)

After the characterization result, the pivot (`SCKD_Implementation_Playbook.md`) proposed B1: the
per-sample knot code S(x) exposes spline-routing **collapse** that z-effective-rank can't see.
Gate **H4** (revised): does layer-0 S(x)-coverage carry structural-health signal *distinct from
and additive to* z-rank, across structural conditions? **PASS iff** |Spearman(S-cov, z-rank)| <
0.90 AND partial-corr(S-cov, AUROC | z-rank) p < 0.05.

**Key realization (Deviation D2.3):** the canonical S(x) is the encoder **layer-0** code, and the
layer-0 grid is a **fixed buffer** — so S(x)-coverage is a fixed-grid *quantile of the input*,
**independent of any trained weight**. The gate is therefore decided by a **training-free** coverage
sweep (no trained model can change these numbers), across all 5 datasets × a grid_range sweep
(`runs/results/spec_h4/{h4.csv,h4_verdict.md}`).

| dataset | F | grid [-1,1] (saturated) | grid [-2,2] (healthy) | grid [-30,30] (absurd) |
|---|---|---|---|---|
| | | dcf / occH / active | dcf / occH / active | dcf / occH / active |
| yeast | 103 | 1.000 / 6.64 / 1.000 | 1.000 / 6.50 / 1.000 | 0.008 / 6.02 / 0.504 |
| scene | 294 | 1.000 / 7.63 / 0.973 | 1.000 / 7.50 / 0.934 | 0.116 / 7.07 / 0.523 |
| emotions | 72 | 1.000 / 6.28 / 0.998 | 1.000 / 6.13 / 0.979 | 0.039 / 5.66 / 0.517 |
| mediamill | 120 | 0.999 / 6.80 / 1.000 | 0.998 / 6.64 / 1.000 | 0.006 / 6.17 / 0.557 |
| bibtex | 1836 | 0.997 / 8.98 / 0.777 | 0.997 / 8.97 / 0.754 | 0.977 / 8.91 / 0.585 |

**Three nails (verdict = H4 FAIL):**
1. **distinct_codes_frac (the PRIMARY S-cov scalar) is degenerate** — across the two pre-registered
   grids × 5 datasets it stays in **[0.9973, 1.0000]**. With 100s–1000s of features the per-sample
   code space is astronomical, so every test sample is unique regardless of grid health. No variance
   ⇒ Spearman/partial-corr are undefined; the gate can't even be computed as written.
2. **The pre-registered "saturated" knob is backwards** — shrinking grid → [-1,1] *raises* coverage
   on **5/5** datasets (standardised data concentrates near 0, so a narrower grid bins the center
   *finer*). It does not induce collapse; there is no S-coverage variance tied to health.
3. **Layer-0 coverage didn't flag the real H0 collapse** — bibtex at the validated grid is healthy
   (active 0.754, occH 8.97), yet bibtex was the H0 dead-spline failure. That collapse is a
   **deeper-layer** phenomenon (fixed by inter-layer LayerNorm); layer-0 input routing is
   health-blind. Only an *absurd* grid width ([-30,30]) collapses layer-0 coverage — an artificial
   condition, not the H0 mechanism.

**Decision:** per the pre-registered rule, **B1 is falsified at the instrument level** → fall back
to **A1 (knot distillation, gate H5)** / the regime paper. No GPU sweep was spent (D2.3 made the
gate cheaply decidable). The `main` characterization floor (H0+H1+four nulls) is untouched.

---

## 12. PIVOT — A1 Knot Distillation: GATE H5 PASS (oracle ceiling has real headroom)

A1 asks a different question from B1: not "does S(x) *diagnose* collapse?" but "is S(x) *worth
distilling into the representation*?" Gate **H5** is the oracle-ceiling test (KPAC-style, decisive):
train KAN+InfoNCE on **mediamill**, 5 seeds; hand the downstream linear probe the **true** one-hot
S(x) alongside the encoder repr and measure ΔAUROC over the repr-only probe. If even *perfect* S(x)
buys little, a learned KD loss (which only approximates S(x)) cannot beat it. Plus a tautology
check: can `z` already predict S(x)? **PASS iff** ΔAUROC ≥ **+1.0** macro-AUROC point AND z→S
accuracy **< 0.95**. (`runs/results/spec_h5/{h5.csv,h5_verdict.md}`.)

| seed | baseline AUROC | oracle AUROC | Δ (pp) | z→S acc |
|---|---|---|---|---|
| 42 | 0.6916 | 0.7184 | +2.685 | 0.6696 |
| 1337 | 0.7130 | 0.7345 | +2.145 | 0.6733 |
| 2024 | 0.7009 | 0.7218 | +2.094 | 0.6634 |
| 7 | 0.6939 | 0.7234 | +2.959 | 0.6717 |
| 9001 | 0.6929 | 0.7182 | +2.538 | 0.6681 |
| **mean** | **0.6985** | **0.7233** | **+2.484 ± 0.327** | **0.6692 ± 0.0034** |

**Verdict = H5 PASS** on both legs:
- **Headroom:** the oracle adds **+2.484 ± 0.327 pp** macro-AUROC — well over the +1.0 bar, and
  consistent across all 5 seeds (+2.09…+2.96). Perfect knowledge of the input's spline routing is
  genuinely useful downstream on high-cardinality data.
- **Not a tautology:** z→S accuracy is only **0.669** (≪ 0.95) — the post-projector embedding does
  *not* already determine S(x), so a loss that distils S into the representation has real work to do.

**Why this is larger than the KPAC ceiling (Stage 9.6, +0.0135 / ~4%).** KPAC's oracle was a
*label-Jaccard attraction weight* — a narrow mechanism. H5's oracle instead concatenates the full
one-hot S(x) (I·(G+p) = 960 binary input-quantile features) as *features* to the probe — exactly the
channel the KD loss targets (push the repr to linearly encode S). Different mechanism, real ceiling.

**Caveat (honest framing for the sweep).** +2.484 pp is an **upper bound** on what KD can reach: it
assumes the loss could make the repr *perfectly* linearly encode S(x). The Stage 6 sweep must show
the *learned* loss captures a meaningful fraction of this AND beats the required controls
(shuffled-S, raw-quantile-bin, same-encoder KAN+DCL vs +KD). H5 says "worth building," not "KD wins."

**Pivot status:** H4 FAIL + H5 PASS → per the SCKD decision tree, **A1 (knot distillation) becomes
the contribution; B1 → descriptive appendix.** Proceed to Stage 6 (A1 KD sweep). The `main`
characterization floor remains the fallback.

---

## 13. PIVOT — A1 KD sweep (Stage 6): NOT SUPPORTED — generic binning beats the knot code

H5 said S(x) has downstream headroom; Stage 6 asks whether a *learned* loss distilling S(x) into the
representation delivers it, **against the controls a reviewer demands**. Strict **same-encoder**
discipline (the Stage 9 lesson): every number is vs same-encoder **KAN+DCL**; the headline is the
**`kd_real − kd_shuffled`** gap (does the *structure* of S(x) matter, vs the same aux machinery with
the code shuffled?), and **`kd_rawbin`** tests whether the encoder's *own* code beats *generic*
quantile binning. λ fixed at 0.5 (not tuned). 5 seeds. (`runs/results/sweep_sckd/{tables.csv,verdict.md}`.)

**Mediamill internal gate:** `kd_real − kd_shuffled = +0.0252` (p=0.000) → PROCEED. Then all 5 sets ran.

| dataset | kan_dcl | kd_real | kd_shuffled | kd_rawbin | real−dcl | **real−shuffled** (p) | real−rawbin (p) |
|---|---|---|---|---|---|---|---|
| mediamill | 0.6924 | 0.7146 | 0.6893 | **0.7198** | +0.0221 | **+0.0252** (0.000) | **−0.0053** (0.998) |
| bibtex | 0.8486 | 0.8548 | 0.8561 | 0.8533 | +0.0062 | **−0.0014** (0.640) | +0.0014 (0.339) |
| yeast | 0.6844 | 0.6856 | 0.6843 | 0.6857 | +0.0012 | +0.0013 (0.264) | −0.0001 (0.523) |
| scene | 0.9295 | 0.9304 | 0.9266 | 0.9310 | +0.0009 | +0.0038 (0.009) | −0.0006 (0.633) |
| emotions | 0.8223 | 0.8253 | 0.8247 | 0.8219 | +0.0030 | +0.0006 (0.425) | +0.0033 (0.139) |

**Why A1 is NOT SUPPORTED** — the two controls dismantle it on the high-cardinality sets:
1. **Generic binning beats the knot code (mediamill).** `kd_rawbin` (0.7198) > `kd_real` (0.7146):
   real−rawbin = **−0.53 pp** (p=0.998). The downstream gain is "predict *some* structured binning of
   the input as an aux task," **not** the encoder's *own* spline code S(x). The thesis's specificity
   claim fails — a generic quantile-bin pretext does it at least as well.
2. **No structure signal on bibtex.** `kd_real − kd_shuffled = −0.14 pp` (p=0.64): the real code does
   not beat its own shuffled control on the second high-card set.
3. **z→S ablation is mixed** — h→S > z→S on mediamill (+1.44 pp, consistent with the projector-
   bottleneck story) but h→S < z→S on bibtex (−0.33 pp), so even the ablation doesn't hold up.

**Reconciling with H5.** The +2.48 pp oracle ceiling was *real* but **not specific to S(x)**: it was
the value of handing the probe *any* structured binning of the input as extra features — exactly what
`kd_rawbin` reproduces and slightly exceeds. The oracle measured "structured-input-features help,"
which the knot code is merely one instance of (and not the best one).

**Verdict: A1 NOT SUPPORTED.** Both pivot lanes are exhausted (B1 falsified §11; A1's KD loss loses to
its controls). This is consistent with the whole arc: the knot signal is **real but never
downstream-decisive** — not as a canceller (KPCL, §9), an attractor (KPAC, §9.6), or a distillation
target (A1, here). **Ship the characterization paper on `main`**; the pivot work lives on
`feature/structural-collapse` as a documented, well-controlled set of negatives.

---

*Provenance: tables above are computed by the drivers in `scripts/smoke/` (baselines/sweeps) and
`scripts/specs/` (decision-grade H0/H1/H4/H5, A1 sweep), saved under `runs/results/`. Full deviation
log in `Deviations_claude_code.md`; gate verdicts also in `BUG_claude_code.md`.*
