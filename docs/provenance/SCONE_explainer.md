# SCONE_Explainer.md — Architecture & Rationale (the "why")

**Project:** SCONE — **S**pline-native **C**ontrastive **O**bjective with **N**ative **E**dge-terms.
A contrastive loss for KAN encoders whose novel terms — a closed-form B-spline **curvature
penalty** and a **per-feature redundancy-reduction** term on the KAN's additive edge
decomposition — are literally undefined for an MLP. The moat lives in the **loss**, not the
augmenter (SPLICE) and not a detached weighting signal (KPCL).

This is the in-repo source of truth for *what the method is and why every piece is shaped
the way it is*. `CLAUDE.md` and `SCONE_Implementation_Playbook.md` cross-reference this
document by section number:

- **§0** — provenance: what the two prior projects proved and falsified, and how each
  verdict shaped a SCONE design decision.
- **§3** — the moat (Proposition 1, loss-located): why an MLP cannot have this loss.
- **§4** — the loss in detail (Omega construction, per-feature term, the lambda protocol).
- **§5** — training (purely additive — no min-max, no detached side-channel).
- **§6** — evaluation and the moat ablation.
- **§8** — gate rationale (what each H0–H5 verdict means for the thesis).

Notation is plain-text and consistent with the prior repos: `phi_{q,p}` is the edge function
from input p to unit q, `theta`/`omega` the encoder/head parameters, `tau` the NT-Xent
temperature, `G` grid size, `k` spline order (k=3, cubic), `c` spline coefficients,
`Omega` the curvature Gram matrix, `lambda_C`/`lambda_F` the curvature / per-feature loss
weights, `m` the encoder hidden width, `D` the input feature count, `B` the batch size.

---

## §0. Provenance — evidence inherited from KPCL/KURC and SPLICE

SCONE is the third project in a line. Every design choice below is a direct response to a
**recorded verdict** in one of the two prior repos. This table is the spine of the thesis
narrative and must be cited in the write-up.

| Prior verdict (recorded) | What it proved/falsified | SCONE design response |
|---|---|---|
| **KPCL H0 re-gate PASS**: KAN+LN >= MLP on 4/5, KAN+LN >= **MLP+LN** on 3/5 multi-label datasets, param-matched <=0.17% (`h0_regate_verdict.md`) | The KAN-encoder premise is REAL on multi-label tabular data, given the LayerNorm grid-range fix; the edge survives the normalization control and concentrates on high-label-cardinality sets (mediamill 101 labels: +0.027 over MLP+LN; bibtex 159: +0.050) | **Stage 4 / Gate H0 replicates exactly this recipe** (LN, grid (-2,2), G=5, k=3, L=2, hidden 128, head 64, wd>=1e-4, MLP+LN control) before any new code earns compute. The validated premise is SCONE's floor. |
| **KPCL H2 FAIL — the decisive decomposition**: `kan_kpcl − kan_infonce` = −0.001…−0.016 on every dataset; the mediamill "win" was entirely the encoder (`sweep/verdict.md`) | A loss-located mechanism must be judged at the **same encoder**; vs-MLP comparisons conflate encoder and loss | **Gate H2 (primary) is same-encoder by construction**: KAN+SCONE vs KAN+NT-Xent, identical architecture, seeds, init, augmentation. No conflated headline. |
| **KPCL failure diagnosis (likely)**: w_ik was computed on **augmented** inputs; feature-mask + noise perturb the spline intervals, so the training-time signal was far noisier than the clean-input H1 signal (0.64 AUC) | A loss signal read from per-batch **activations** is exposed to augmentation noise | **L_curv reads parameters, not activations**: c^T Omega c depends only on the spline coefficients, which are identical for both views and every batch. The curvature term is structurally immune to the documented KPCL failure mode. (L_feat does read activations; it is the secondary term and carries this risk explicitly — §9.) |
| **KURC H3 FAIL — magnitude, not direction**: at lambda_occ=0.1, uniformity −0.013 nats (target −0.1), eff_rank +0.4…+1.4 — right direction, ~8x too weak; raising lambda post-hoc would have been tuning-to-the-gate | Spline-side regularizers DO move geometry the right way; a single conservative lambda is how a true effect gets recorded as a FAIL | **The lambda grid is wide and pre-declared** ({0, 1e-4, 1e-3, 1e-2, 1e-1, 1}), and lambda is **selected on VALIDATION probe AUROC** per dataset — sweeping is part of the registered protocol, not an amendment. Geometry (uniformity/eff_rank) is a mechanism diagnostic, never a gate. |
| **SPLICE H1 FAIL (closed)**: the warp augmenter lost to corruption (mean −3.31 pp) even though the spline beat its param-matched MLP control on 3/4 (open_payments MLP warp collapse 0.532±0.064) | "Spline beats matched MLP at the same job" survived; "that job (warping) is the right intervention" did not | SCONE intervenes where nothing is replaced: NT-Xent stays untouched, the augmentation stays the validated one, and the new terms are **purely additive** with lambda=0 in the selection grid — the worst case is the baseline, not a regression. |
| **SPLICE H3 FAIL**: at honest model-level parity (G=3, narrow widths), KAN encoder+head were parity-to-worse on the high-cardinality suite | The KAN encoder premise does NOT transfer to that benchmark at parity | SCONE runs on the **multi-label suite where the premise is validated** (yeast, scene, emotions, mediamill, bibtex), not the SPLICE suite. The high-cardinality story is reframed as a **label**-cardinality story (§3.2), which is what the data actually showed — twice. |
| **SPLICE/KPCL process lessons**: spec-before-sweep, pre-declared one-shot amendments, STOP-and-debug on contradicting specs, R1 parity tooling, GPU raise-don't-fallback, `OUT.mkdir` before first CSV, utf-8 verdict files | The discipline is what made the negative results publishable | All carried into CLAUDE.md and the Playbook verbatim. |

**The one-sentence thesis.** *Two mathematical objects exist only inside a spline network —
the closed-form curvature energy of every edge and the exact per-feature additive
decomposition of the first layer — and turning them into contrastive loss terms improves a
validated KAN contrastive learner in a way an equal-parameter MLP, whose only analogue is
weight decay, cannot replicate.*

---

## §1. Problem statement and scope

We are given tabular **multi-label** datasets: features `x in R^D` (dense float32,
standardized with TRAIN-only statistics), labels `Y in {0,1}^L`. The five benchmarks are
yeast (L=14), scene (6), emotions (6), mediamill (101), bibtex (159) — loaded from the
LibSVM multi-label collection and OpenML (the scikit-multilearn server is dead; the working
mirrors and the label-less-row parser fix are inherited from KPCL D1.1/D1.2).

The goal is to pretrain an encoder `f_theta` with SimCLR-style contrastive SSL so that the
frozen representation `h = f_theta(x)` supports a strong **linear probe** (macro-AUROC, mAP
over L one-vs-rest tasks). The probe is the gate metric; alignment, uniformity, and
effective rank are mechanism diagnostics.

**Why a many-label probe is the right stress test for this loss.** A macro-AUROC probe over
L labels needs L (approximately) independent useful directions in `h`. Dimensional collapse
— embeddings spanning a low-rank subspace, documented for InfoNCE by Jing, Vincent, LeCun &
Tian (ICLR 2022) even in the presence of negatives — costs a 101- or 159-label probe far
more than a binary one. The prior repo's own numbers point the same way: the KAN encoder's
advantage concentrated exactly on mediamill/bibtex, and KURC's anti-collapse term moved
eff_rank in the right direction. SCONE's two terms are both anti-collapse mechanisms; the
many-label sets are where they have the most rank to rescue.

---

## §2. Background: the three objects we recombine

### §2.1 NT-Xent and its relevant failure modes
For two views with L2-normalized projections z (norm clamped at 1e-12, pitfall 1):

```
ell(i,j) = -log [ exp(sim(z_i, z_j)/tau) / sum_{k != i} exp(sim(z_i, z_k)/tau) ]
```

SCONE does not modify this loss; it adds to it. The failure modes the additions target:

1. **Dimensional collapse** (Jing et al. 2022): strong augmentation + implicit low-rank bias
   of gradient updates drive embeddings into a low-rank subspace even with negatives. This
   directly caps a many-label linear probe.
2. **Alignment/uniformity tradeoff** (Wang & Isola 2020): InfoNCE asymptotically optimizes
   alignment + uniformity; nothing in it prevents a few input features from dominating the
   representation while others are discarded.
3. (Context, not a target: temperature brittleness, negative-positive coupling. tau stays
   fixed at the prior repos' validated value; DCL-style fixes are orthogonal and not used,
   to keep the baseline identical to the validated one.)

### §2.2 KAN edges and the four B-spline facts SCONE uses
A KANLayer edge is `phi_{q,p}(t) = w_b[q,p]*SiLU(t) + sum_{c=1}^{G+k} W[q,p,c] * B_c(t)`,
with `B_c` cubic B-splines on a uniform grid over `grid_range`, extended by k knots per side
(exactly the KPCL `spline_kan.py` layer, which is reused verbatim including the
parameter-free inter-layer/pre-head **LayerNorm** — the grid-range fix that the H0 re-gate
validated). The four structural facts:

1. **Curvature is a quadratic form in the coefficients.** For a spline
   `s(t) = sum_c W_c B_c(t)`,
   ```
   J[s] = integral_a^b (s''(t))^2 dt = W^T Omega W,
   Omega_{cd} = integral_a^b B_c''(t) B_d''(t) dt
   ```
   Omega is symmetric, positive-semidefinite, **band-diagonal** (bandwidth k: B-splines with
   non-overlapping support have zero entry), depends only on the knot grid, and — because
   the grid is uniform and shared across every edge of a layer — is **one (G+k)x(G+k)
   matrix per layer**, precomputed once. This is the classical smoothing-spline
   (Wahba/O'Sullivan) roughness penalty.
2. **The nullspace of Omega is the affine functions.** A spline with zero second derivative
   everywhere is a straight line; its coefficients lie in Omega's 2-dimensional nullspace.
   This is the mathematical fact that separates curvature from weight decay (§3).
3. **B-spline derivatives are closed-form coefficient differences** (de Boor): the
   derivative of a degree-k spline is a degree-(k-1) spline whose coefficients are scaled
   first differences of W. Used to build Omega exactly and for diagnostics.
4. **The first layer is exactly feature-additive.** Pre-activation unit q of layer 0 is
   `h_q = sum_p phi_{q,p}(x_p)`. The contribution of input feature p is the vector
   `z^{(p)} = [phi_{1,p}(x_p), ..., phi_{m,p}(x_p)] in R^m`, and
   `sum_p z^{(p)} = h` **exactly** (base path included). This decomposition is free for a
   KAN and requires O(D) separate sub-networks for an MLP — the identical argument SPLICE's
   Proposition 1 made for the augmenter, relocated to the loss.

### §2.3 Novelty boundary (deep-research verdict, to be cited in the write-up)
No prior work places B-spline curvature, spline-coefficient structure, or a per-feature
additive KAN decomposition **inside** a contrastive loss. Khan-GCL (arXiv:2505.15103) uses
KAN coefficients to generate hard negatives — the loss is standard InfoNCE + a hard-negative
term. Contrastive-KAN (arXiv:2507.10808) swaps in a KAN encoder under a vanilla loss.
Curvature penalties on KANs exist only as supervised regularizers (e.g. Free-Knots KAN,
arXiv:2501.09283); per-edge spline importance exists only for supervised feature selection
(arXiv:2509.23366). SCONE's combination — spline-native terms as *contrastive* loss
components, with a pre-registered equal-parameter moat ablation — is the contribution.

---

## §3. Core idea and the structural moat

### §3.0 The loss
```
L_SCONE = L_NT-Xent  +  lambda_C * L_curv  +  lambda_F * L_feat
```

- `L_curv` = mean over all spline edges (encoder and head KAN layers) of `W_e^T Omega W_e`
  — the curvature energy of every learned univariate function.
- `L_feat` = a Barlow-Twins-style redundancy-reduction term computed **per input feature**
  on the layer-0 additive contributions `z^{(p)}` of the two views (§4.2).
- `lambda_C = lambda_F = 0` recovers NT-Xent **exactly** (unit-tested to 1e-7) — the SCONE
  analogue of SPLICE's "sigma=0 recovers identity" and KPCL's "gamma=0 recovers InfoNCE".

### §3.1 Proposition 1 (loss-located) — why an MLP cannot have this loss
**(i) The curvature term.** `W^T Omega W` requires a knot grid to define Omega. An MLP edge
is a scalar weight; "the integral of the second derivative of the edge function" is not
merely hard to compute — the object is **undefined**. Requesting `curvature_gram()` on an
MLP module raises `NotImplementedError` (R9), exactly as knot extraction did in both prior
repos.

The honest question is whether an MLP has a *surrogate*. It has exactly one: **weight
decay**, `||W||^2 = W^T I W`. The mathematical difference is the nullspace and the
anisotropy: Omega annihilates affine functions (a steep, useful, perfectly smooth linear
edge costs **zero** curvature but a large weight-decay penalty) and penalizes only the
wiggle; weight decay shrinks everything isotropically, including the linear trends a
representation needs. The moat ablation (§6.2) therefore gives the MLP its best shot —
the same lambda grid applied to **extra** weight decay, selected on validation identically —
and tests whether the surrogate buys the MLP what curvature buys the KAN. Proposition 1
predicts it cannot, because the two penalties prefer different function classes.

**(ii) The per-feature term.** `L_feat` requires the exact decomposition
`h = sum_p z^{(p)}`. A single MLP layer computes `sigma(W x + b)`: W mixes all coordinates
before the nonlinearity, so no per-feature contribution vector exists without instantiating
D separate sub-networks at O(D) parameter cost — verbatim SPLICE Proposition 1. For the
per-feature term there is **no MLP surrogate arm at all**; the playbook records this as a
structural impossibility (the strongest form of the moat), and the code raises.

> **THE MOAT, stated for a loss.** The claim is not "regularization helps contrastive
> learning" (that would be architecture-agnostic and weak). The claim is the
> **interaction**: `(KAN+SCONE − KAN+NT-Xent) > (MLP+bestWD − MLP+NT-Xent)`, paired
> bootstrap p<0.05 — the spline loss must buy the KAN more than the best available
> surrogate buys the MLP, at parameter parity (±15%, R1), with lambda selected by the
> identical validation protocol on both sides. That difference-of-differences is gate H3.

### §3.2 Why this is the right intervention (and the others weren't)
SPLICE showed the spline wins *as a warp* but warping loses *as an augmentation family* —
the intervention point was wrong. KPCL showed the knot signal is real but injecting it as a
detached denominator weight adds nothing — the injection mechanism was wrong (noisy,
activation-read, gradient-isolated by design). SCONE's terms differ on both counts:

1. **Nothing is replaced.** The baseline NT-Xent gradient field is preserved at every point;
   the new terms only add a (small, lambda-scaled) pull toward smoother edges and
   decorrelated per-feature contributions. There is no "family swap" that can lose to the
   incumbent the way warping lost to corruption.
2. **L_curv is on the gradient path and noise-free.** Unlike KPCL's detached w_ik, the
   curvature term differentiates directly into the spline coefficients, and unlike any
   activation statistic it is identical for both views and unaffected by augmentation
   randomness — it removes precisely the failure channel that the KPCL post-mortem
   identified.
3. **The mechanism matches the validated regime.** Both terms fight rank collapse and
   feature dominance; the KAN advantage (twice measured) lives on the many-label sets where
   rank is the binding constraint. The pre-registered mechanism prediction (H5) is that
   SCONE's gain correlates with label cardinality across the suite — the same
   dose-response logic as SPLICE H4, with the variable the data actually supported.

---

## §4. The loss in detail

### §4.1 The curvature term L_curv
**Omega construction (one per KANLayer, at build time).** The layer's grid is uniform over
`grid_range` with G intervals, extended by k per side; the basis has G+k functions. Compute
`B_c''` analytically via the de Boor derivative formula applied twice (degree k -> k-2;
for cubic splines B'' is piecewise linear), then
`Omega_{cd} = integral_a^b B_c''(t) B_d''(t) dt` with 2-point Gauss-Legendre per knot
interval — **exact** for the piecewise-degree-2 integrand. Integrate over `[a, b] =
grid_range` only (the data-supported region; the extension margins host boundary basis tails
and are excluded, documented). Register Omega as a buffer; band structure means entries with
`|c-d| > k` are exactly 0 (asserted).

**The term.** With spline coefficients `W` of shape (O, I, G+k) per layer:
```
L_curv = (1 / n_edges) * sum_layers einsum("oic,cd,oid->", W, Omega_layer, W)
```
over the encoder's KAN layers and the KAN head. The SiLU base path is excluded — it is a
fixed-shape residual whose "curvature" is not learnable structure; the penalty targets the
learned spline wiggle only (documented; ablatable).

**Required unit tests (R3-style, binding before any run):**
1. `lambda recovery`: lambda_C=lambda_F=0 -> `loss == nt_xent` to 1e-7.
2. `MLP raises`: lambda_C>0 with an MLP encoder/head -> NotImplementedError, no silent 0.
3. `nonnegativity + affine nullspace`: W^T Omega W >= 0 always; coefficients reproducing an
   exactly linear spline (Greville abscissae) give W^T Omega W == 0 to 1e-8 — **this single
   test is what distinguishes the term from weight decay**, which would be > 0.
4. `Gram correctness`: Omega matches brute-force numerical integration of B_c'' B_d'' on a
   4096-point grid to 1e-4, and is band-k.
5. `gradient flows`: d(L_curv)/dW is nonzero for a wiggly spline, zero for a linear one.

### §4.2 The per-feature term L_feat
**Contributions.** For the encoder's **layer 0** (the only layer where the decomposition is
exact on input features), the contribution of feature p for a batch is
```
Z^{(p)}[n, q] = w_b[q,p]*SiLU(x[n,p]) + sum_c W[q,p,c] * B_c(x[n,p])     # (B, m)
```
computed in one einsum from the already-evaluated basis tensor (B, I, G+k); additivity
`sum_p Z^{(p)} = layer0_preact` is asserted in a unit test (1e-5).

**The term.** For the two views A, B, per feature p: column-standardize Z^{(p),A}, Z^{(p),B}
over the batch, form the cross-correlation `C^{(p)} = (1/B) Z^{(p),A,T} Z^{(p),B}` (m x m),
and
```
L_feat = (1/|P|) sum_{p in P} [ sum_q (1 - C^{(p)}_{qq})^2  +  mu * sum_{q != r} (C^{(p)}_{qr})^2 ]
```
with mu = 5e-3 (the Barlow Twins default). **Feature subsampling:** P is a fresh random
subset of `min(D, 64)` features per step — the full (B, m, D) contribution tensor on bibtex
(D=1836) is ~240MB and unnecessary; subsampling is an unbiased estimator of the mean over
features (documented; subset size Hydra-driven).

**Honest exposure.** L_feat reads per-view activations, so unlike L_curv it IS exposed to
augmentation noise — the KPCL failure channel. That is exactly why it is the secondary term
(gate H4, run only after the curvature verdict) rather than the primary, and why its
invariance diagonal (C_qq -> 1) is computed across the two views: the term *uses* the view
noise as its invariance signal instead of being silently corrupted by it.

**Tests:** decomposition-sums-to-layer (1e-5); MLP raises; lambda_F=0 recovery;
subsample estimator sanity (full-D vs subsampled mean agree within tolerance on D=8
synthetic).

### §4.3 R7 contract — named components
The loss returns `dict[str, Tensor]`, never a bare scalar:
`loss, info_nce_component, curv_component, feat_component, lambda_c, lambda_f, temperature,
pos_sim_mean, neg_sim_mean` (curv/feat components present and equal to 0.0-tensors when
their lambdas are 0, so the CSV schema is stable across arms). Tests verify all keys.

### §4.4 The lambda protocol (pre-registered; the anti-KURC rule)
- Grids: `lambda_C in {0, 1e-4, 1e-3, 1e-2, 1e-1, 1}`; `lambda_F in {0, 1e-3, 1e-2, 1e-1}`.
  Wide on purpose — KURC's verdict said a single conservative value records a true effect
  as a FAIL.
- **Selection is on the VALIDATION linear probe** (mean macro-AUROC over seeds, per
  dataset). The TEST probe is computed for every run but consulted exactly once, at verdict
  time, at the selected lambda*. Selecting on val and reporting test is the registered
  protocol, so the sweep is not tuning-to-the-gate.
- `lambda=0` is **in** the grid: if nothing helps, selection returns the baseline and the
  gate fails honestly at ~zero margin instead of a regression — the bounded-downside
  property ("can never be worse than the baseline in expectation") that the deep-research
  design demanded.
- The identical protocol (same grid, same val selection) is applied to the MLP's
  extra-weight-decay surrogate in the moat ablation. Symmetry is what makes H3 fair.

### §4.5 Hyperparameters and defaults

| Component | Default | Rationale |
|---|---|---|
| Encoder / head | KAN L=2 hidden 128 / KAN L=1 out 64, **+ parameter-free LayerNorm** | the exact KPCL H0-PASS recipe; LN is the validated grid-range fix |
| Grid / order | G=5, k=3, grid_range (-2,2) | KPCL recipe; Omega is (8x8) per layer |
| Weight decay (KAN) | >= 1e-4, kept ON in all arms | partition-of-unity nullspace (pitfall 2); curvature is complementary (different nullspace), not a replacement |
| tau | 0.5 (prior repos' value) | identical across all arms; never swept |
| Augmentation | feature-mask + Gaussian noise + mixup, KPCL strengths | the validated view generator; SCONE does not touch it |
| lambda_C / lambda_F | selected per §4.4 | pre-registered grid + val selection |
| mu (Barlow off-diag) | 5e-3 | Barlow Twins default |
| Feature subsample | min(D, 64) per step | bibtex memory; unbiased |
| Batch / epochs | 256 / spec 25, full 100 | KPCL spec tier / SPLICE full tier |
| Seeds | [42, 1337, 2024, 7, 9001] | house standard |
| Device | **cuda, required** | raise if unavailable (R9); all gate runs on GPU |

---

## §5. Training procedure

There is deliberately **no new training machinery**: no min-max (SPLICE Regime B risk), no
detached side-channel (KPCL), no schedule. One optimizer, one backward pass.

```
Algorithm 1 — SCONE pretraining (one minibatch)
  v1, v2  <- two_views(x)                     # KPCL augmentations, unchanged
  h1, h2  <- f_theta(v1), f_theta(v2)         # KAN encoder (+LN)
  z1, z2  <- l2norm(g_omega(h1)), l2norm(g_omega(h2))
  L_nt    <- NT-Xent(z1, z2; tau)
  L_c     <- mean_e  W_e^T Omega W_e          # parameters only; views irrelevant
  L_f     <- per-feature Barlow on layer-0 contributions of (v1, v2)   # if lambda_F>0
  L       <- L_nt + lambda_C * L_c + lambda_F * L_f
  update theta, omega by grad(L)              # single descent; nothing detached
```

Optional curvature warmup (lambda_C ramped over the first 10% of steps) exists as a Hydra
flag, default **off** — a knob is only turned if a spec STOP demands it, and then via a
pre-declared amendment.

---

## §6. Evaluation and the experiments that prove the claims

### §6.1 Protocol
Pretrain on train; freeze `f_theta`; linear probe (BCE linear head on frozen h) reporting
macro-AUROC and mAP on test, with the probe ALSO scored on **val** (the lambda-selection
signal). Geometry diagnostics (alignment, uniformity, effective_rank) recorded per run.
5 seeds, paired seed-level bootstrap (B=10000, one-sided) for every gate comparison. Full R8
artifacts per run; spec-before-full per stage.

### §6.2 The ablation table that proves the moat

| Arm | Encoder | Loss | Role |
|---|---|---|---|
| K0 | KAN+LN | NT-Xent | same-encoder baseline (the bar KPCL's loss failed to clear) |
| **K+C (ours)** | KAN+LN | NT-Xent + lambda_C* L_curv | **primary claim (H2)** |
| K+F | KAN+LN | NT-Xent + lambda_F* L_feat | fallback/secondary (H4) |
| K+CF | KAN+LN | both | combination (H5) |
| M0 | MLP+LN (param-matched ±15%) | NT-Xent | architecture baseline |
| M+WD | MLP+LN | NT-Xent + extra weight decay, same grid + val selection | **the moat surrogate (H3)** |
| M+F | — | — | structurally impossible (NotImplementedError) — recorded as such |

The decisive row is the pair (K+C − K0) vs (M+WD − M0): gate H3. A K+C win over K0 without
H3 is still a positive result, honestly reframed as an architecture-coupled regularizer
rather than a moat (§8).

### §6.3 Predicted outcomes (falsifiable, written before any run)
K+C > K0 with the gain concentrated on mediamill/bibtex; M+WD ≈ M0 (weight decay's best
value already found by the baseline's own tuning, extra WD shrinks useful linear structure);
eff_rank(K+C) > eff_rank(K0) on the many-label sets (mechanism); K+F's gain smaller and
noisier than K+C's (activation exposure). If selection returns lambda_C*=0 on >=3/5
datasets, the curvature hypothesis is dead at this design point and H4 takes over.

---

## §7. Why we expect a positive result (summary)

1. **Validated floor.** Stage 4 first replicates the only KAN-beats-MLP result either prior
   project produced (KPCL H0, with its exact recipe and the MLP+LN control). SCONE builds
   on a premise that has already passed, on the datasets where it passed.
2. **Bounded downside by construction.** lambda=0 sits in the pre-registered selection
   grid; the worst case of the whole method is the baseline, not a regression. SPLICE lost
   by *replacing* a component; SCONE replaces nothing.
3. **The right comparison.** The primary gate is same-encoder — the decomposition that
   exposed KPCL's null is built into SCONE's headline from day one.
4. **A noise-free signal.** L_curv differentiates into parameters and is invariant to the
   augmentation randomness that (per the recorded post-mortem) most plausibly killed KPCL's
   training-time signal.
5. **Mechanism matched to the measured regime.** Both terms fight rank collapse and feature
   dominance; the validated KAN advantage and KURC's directional geometry effect both live
   exactly where rank binds (101/159-label probes).
6. **Magnitude lesson applied.** The lambda grid spans four orders of magnitude with
   val-based selection registered upfront — the single-conservative-lambda failure mode
   (KURC) cannot recur.
7. **Honesty.** None of this guarantees a positive empirical result; it bounds the downside
   at zero, maximizes the prior on the upside, and pre-registers every fallback so that
   any outcome is a reportable verdict, not a dead end.

---

## §8. Gate rationale — what each verdict means for the thesis

Gates are pre-registered, binding, recorded with commit hash. Each has a cheap **spec**
(1 seed unless marked decisive, yeast, <=25 epochs, GPU) that must pass before the full
multi-seed sweep. A spec that contradicts its hypothesis is a STOP-and-debug signal.

- **H0 (premise replication — decisive spec, 3 seeds).** KAN+LN >= MLP+LN under NT-Xent
  (linear probe macro-AUROC) on **>=3/5** datasets, param-matched ±15%, the exact KPCL
  recipe. *Why first:* SCONE is a loss FOR KAN encoders; if the encoder premise does not
  replicate in the fresh codebase, nothing downstream is interpretable. Includes the
  grid-health diagnostic (out-of-grid %, partition-of-unity coverage, spline share) — if
  H0 fails WITH unhealthy splines, fix the implementation first (the KPCL precedent); if it
  fails with healthy splines, **STOP and reconsider scope.**
- **H1 (sanity/recovery — binding before any sweep).** Unit tests green AND a paired spec
  run shows SCONE-at-lambda=0 == NT-Xent baseline (same seed, identical probe to 1e-6 with
  identical RNG consumption). FAIL -> implementation bug, nothing else proceeds.
- **H2 (PRIMARY — curvature helps at the same encoder).** K+C(lambda_C* val-selected) beats
  K0 on TEST macro-AUROC on **>=3/5** datasets with mean margin > 0 and paired bootstrap
  p<0.05 on >=2 datasets individually. *Why these thresholds:* KPCL's "+1.5 AUROC" headline
  threshold was unrealistic and made a real-but-modest effect untestable; SCONE registers a
  direction+significance gate instead. FAIL (incl. lambda_C*=0 on >=3 datasets) -> H4.
- **H3 (THE MOAT).** (K+C − K0) > (M+WD − M0), pooled paired bootstrap p<0.05, with M+WD's
  extra weight decay selected by the identical val protocol on the identical grid. PASS ->
  the gain is architecture-coupled: a moat. FAIL with H2 PASS -> reframe as
  "spline-curvature regularization for contrastive KANs" — still a positive, publishable,
  same-encoder result; the moat language is dropped, not the contribution.
- **H4 (fallback — per-feature term).** K+F(lambda_F*) >= K0 on >=3/5 datasets. Its moat
  arm is the structural impossibility itself (no MLP analogue exists). FAIL too -> H5's
  combined arm is skipped and the thesis becomes the characterization paper: a rigorous
  null for spline-native contrastive loss terms, on top of the replicated H0 and the
  inherited SPLICE/KPCL ablations — the third leg of an honest trilogy.
- **H5 (combination + mechanism).** (a) K+CF >= max(K+C, K+F) on >=3/5 (complementarity);
  (b) the per-dataset SCONE gain correlates positively with label count L across the five
  datasets (Spearman rho>0, bootstrap p<0.05) AND the mediamill/bibtex mean margin exceeds
  the yeast/scene/emotions mean margin. *Why:* (b) is the mechanism claim — the gain comes
  from rescued rank where rank binds. FAIL on (b) with H2 PASS -> the win is real but
  general; reframe, don't retract.

### Smoke vs Spec vs Full (house standard)
- **Smoke** (<=10 steps, B=4): pipeline executes. Never evidence.
- **Spec** (1 seed, yeast, <=25 epochs, GPU): de-risks a gate. Decisive ONLY where a gate
  says so (H0: 3 seeds decisive; H1: decisive by definition).
- **Full** (seeds [42,1337,2024,7,9001], 100 epochs, all 5 datasets, GPU): the only runs
  that decide H2–H5.

---

## §9. Risks and honest caveats

- **The central scientific risk: curvature collapses into weight decay.** If the learned
  edges are nearly linear, Omega's anisotropy is moot and K+C ≈ K0 + noise. H3's symmetric
  WD arm and unit test §4.1(3) exist to detect exactly this; if H3 fails the claim degrades
  from moat to regularizer, pre-registered.
- **L_feat reads augmented activations** — the KPCL failure channel. Mitigation: secondary
  status, cross-view invariance framing, and the option (pre-declared as an H4 sub-arm, not
  an amendment) to compute contributions on clean inputs alongside the views.
- **Selection optimism.** Six lambda values x 5 datasets is a selection space; val-only
  selection with test consulted once is the control, and the verdict reports val AND test
  at lambda* so optimism is visible.
- **O(D) memory for L_feat** on bibtex; subsampling is the mitigation and adds estimator
  variance (quantified in the Stage-8 spec).
- **LN interaction.** Curvature is penalized on layers whose *inputs* are normalized — that
  is the regime where the grid is actually occupied, so the penalty acts where the data
  lives; documented, not a bug.
- **Mechanism reframe risk.** The deep-research design targeted high-cardinality
  *features*; the validated premise lives on high-cardinality *labels*. The Explainer
  claims the latter and only the latter; the SPLICE H3 verdict is the recorded reason.
- **Compute honesty.** Omega adds negligible cost; L_feat adds one extra basis einsum and a
  (B,m,|P|) tensor per step; report wall-clock per arm.
- **No guarantee.** The design bounds the downside at the baseline and maximizes the
  probability of a positive result; it cannot manufacture one. Every gate has a
  pre-registered FAIL branch that still produces a thesis.
