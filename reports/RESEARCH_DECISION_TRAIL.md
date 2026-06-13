# RESEARCH_DECISION_TRAIL.md — the experimental journey, and why the final direction

This is the *story*, not the catalogue (the catalogue is `RESULTS_SUMMARY.md`). It records
only the experiments that **shaped the final conclusion** — what we tried, why, what failed,
what we learned, and how each result forced the next decision. Speculative or messy probes
that led nowhere are omitted by design.

The through-line: we started where everyone starts ("is a KAN a better contrastive
encoder?"), found that yes-but-uninteresting, and spent four projects converting it into a
defensible, mechanistic, and honestly-bounded claim about *why*.

---

## Step 0 — the premise (KPCL H0)

**Tried:** swap an MLP encoder for a parameter-matched KAN under plain NT-Xent on
multi-label tabular data. **Found:** the KAN wins, but only after fixing a real bug — the
deeper spline layer's inputs were leaving the grid range, silently collapsing the KAN to an
MLP; a parameter-free inter-layer LayerNorm fixed it (H0: FAIL 2/5 → PASS 4/5). **Learned:**
the advantage is real and **concentrates on high-label-count datasets** (mediamill, bibtex),
and it survives giving the MLP the same LayerNorm — so it is structural, not a normalization
freebie. **Decision:** the encoder premise is the asset; the open question is whether
anything *structural* about the KAN can be turned into a mechanism.

## Step 1 — the first mechanism attempt, and the first hard lesson (KPCL H1–H2)

**Tried:** the KAN's discrete "knot-pattern code" (which spline interval each feature falls
in) as a signal to detect false negatives and reweight the contrastive loss. **Found:** the
signal is *real and MLP-impossible* (H1: ranks false negatives at AUC 0.64 where the
embedding sits at chance) — but feeding it into the loss adds **≈0** downstream (H2 FAIL),
and four follow-ups plus an oracle proved the bottleneck is signal *quality*, not the
injection mechanism. A further pivot showed generic quantile binning matches the knot code.
**Learned (the rules that governed everything after):** (C1) judge a loss at the *same
encoder*; (C3) a weak activation-derived signal adds nothing however you inject it; (C5)
anything read off the *fixed* grid is matched by generic binning — only *learned* spline
content can be KAN-specific. **Decision:** stop using the discrete code; move the
intervention off the loss.

## Step 2 — wrong intervention point (SPLICE)

**Tried:** make the KAN the *augmenter* — a learned monotone spline warp of each feature
axis — instead of random corruption. **Found:** the warp family **loses to plain corruption**
(H1 FAIL, −3.3 pts), even though the KAN warp beats its param-matched MLP warp at the same
job (the MLP warp even collapses a code axis). At honest parity the full KAN lost too (H3).
**Learned:** (C2) never *replace* a validated component — add to it with a zero-recovering
knob so the worst case is the baseline; and "the spline is the right tool for job X" can be
true while "job X is the right intervention" is false. **Decision:** intervene where nothing
is replaced — an *additive* loss term with λ=0 in the grid.

## Step 3 — the additive term that worked, and why it wasn't a moat (SCONE)

**Tried:** add the closed-form B-spline **curvature** energy (∫(s″)² = cᵀΩc, undefined for an
MLP) to NT-Xent, λ=0 recovering the baseline exactly. **Found:** **H2 PASS** — curvature
helps at the same encoder (mediamill +1.1 pts, significant). But **H3 FAIL** — giving the
MLP its closest analogue (extra weight decay), tuned identically, buys it as much or more.
**Learned:** (C4) every *global* parameter penalty has a weight-decay surrogate, so a
"marginal-interaction moat" is structurally the wrong claim. Two clues were left on the
table: λ\* sat at the *top* of the grid (effect truncated), and effective rank *dropped* at
λ\* while the probe improved (an unexplained mechanism). **Decision:** stop chasing the moat
as a loss-term interaction; first find out *where* the encoder advantage actually lives.

## Step 4 — the dissection (the pivot that produced the thesis)

**Tried:** a causal architecture arm. Because a fixed-grid KAN layer is exactly a linear map
over a fixed spline basis expansion e(x), we built **BE-MLP** = a param-matched MLP fed e(x).
If it recovers the KAN, the advantage is the *input interface*; if not, it is the *deep
composition*. **Found (G1, full tier):** **two different mechanisms** — on sparse/high-D
bibtex the interface explains 74 % (and on scene BE-MLP is the best arm outright); on dense
mediamill it explains **0 %** and depth carries everything. Separately (D-B) the KAN sits at
a 2–4× better augmentation-alignment operating point on every dataset, and BE-MLP does *not*
— so the alignment property is a **depth** phenomenon. **Then (G2):** re-opening the
truncated curvature grid gave **+1.9 pts at an interior optimum (λ=30)** on mediamill, and
the *absolute-system* comparison (best KAN vs best MLP at parity) passed **5/5**. **Learned:**
the defensible claim is system-level + mechanistic, not a marginal interaction. **Decision:**
lock the dissection as the thesis spine and stress-test it.

## Step 5 — generalization and the selection failure (follow-up)

**Tried:** new free datasets and a fix for G2's one ugly result (validation picking harmful
λ on tiny datasets). **Found:** the advantage replicates on new *high-label-count* datasets
(enron +5.9, delicious +7.1 full tier) and is **absent on continuous low-L datasets** — so it
tracks **label cardinality, not feature type** (Spearman ρ=0.865, p=0.012, n=7). The 1-SE
selection rule fixes the G2 failure retrospectively (0/5 harmed) and prospectively on most
new data — but on enron, validation and test are **anticorrelated** (tiny val set), so no
val-only rule can work there. **Learned:** the curvature knob is real but only safely
*selectable* on datasets with enough validation mass; small-validation selection is a
genuine limitation, stated openly. **Decision:** report the selection limit honestly; do not
paper over it.

## Step 6 — the explicit moat hunt (and its honest narrowing)

**Tried:** a systematic search for an operation that is KAN-only AND helps — focused on the
*layer-0 additive decomposition* (the one structure an MLP cannot write) on the *augmentation*
lever (the big lever). Best candidates: **M11** (replace zero-masking, which injects a biased
φ(0) into a KAN, by exact marginalization of the masked feature's contribution) and **M7**
(mix per-feature *contributions* off the edge-function curve — a view no input can express).
**Found (full tier):** M11 helps at spec (+1 pt) but **self-repairs at convergence** (P8a
FAIL, +0.15 pt) — curvature subsumes it. M7 **hurts** (off-curve states are out-of-manifold).
But the same experiments produced two *stronger* full-tier-robust facts: the corruption
operator is a **~9× more sensitive design surface** for the KAN than the MLP (P8b), and the
KAN+SCARF baseline beats MLP+SCARF by +3.4 pts under the literature protocol (P10). The
stage-wise dissection (P11) showed the substance: **depth builds invariance without
information loss only in the KAN** (it loses 0.7 pts across depth where the MLP/BE-MLP lose
3–5; on enron its depth layer *adds* 3.9 pts). **Decision:** state the moat at the level the
evidence supports — system + mechanism — and bank the failed sub-ideas as boundaries.

---

## The final direction, and why it is more than "KAN instead of MLP"

> Depth-composed spline edges do two things no parameter-matched MLP system does: they
> construct augmentation invariance **without the information loss** the same depth inflicts
> on a linear network, and they make the **corruption operator** a consequential design
> surface (≈9× sensitivity). The closed-form **curvature** functional is the one reliable
> knob (+1.9 pts at an interior optimum). The resulting KAN systems beat parameter-matched,
> identically-tuned MLP systems within every augmentation protocol tested.

Why this is defensible where "swap the encoder" is not:
1. **It is causal, not correlational** — the BE-MLP arm isolates *which* part of the KAN
   matters (interface vs depth), rather than asserting the whole architecture helps.
2. **It survives the strongest controls four projects could build** — parameter parity, the
   same-encoder rule, the extended weight-decay surrogate, the BE-MLP+WD escape hatch, and
   the literature's own SCARF protocol.
3. **It is mechanistic** — the alignment/uniformity operating point and the stage-wise
   information-vs-invariance trade-off explain *why*, not just *that*.
4. **It is honestly bounded** — the marginal-interaction moat is reported as failed, so the
   claim that remains is one a reviewer cannot dismantle by pointing at weight decay.

## Current limitations

- **Marginal-interaction moat is unproven (failed):** on its own encoder the MLP's weight
  decay matches the KAN's curvature gain. We do **not** claim "curvature helps KANs more than
  WD helps MLPs"; we claim system-level superiority + a depth mechanism.
- **λ-selection on small datasets is unreliable:** validation/test anticorrelation (enron)
  means the curvature knob is only safely selectable with enough validation mass (~2000
  rows); the guard is post-hoc and not prospectively validated.
- **The depth mechanism is characterized, not fully explained:** we show *where* and *what*
  (invariance without information loss) but not the precise functional reason a spline
  composition achieves it where a linear one cannot.
- **Dense high-L coverage is thin:** mediamill is the only freely available dense,
  continuous, high-label dataset; CAL500 is unavailable. Most high-L confirmation is binary
  (enron, delicious, bibtex).
- **Curvature's mechanism (the uniformity story) is only weakly supported** — a direct
  uniformity loss reaches more uniformity but less gain (F4), so uniformity is at most a
  partial mediator; function-space capacity control is the open candidate.

## What can be fixed / future work (priority order)

1. **A fresh-registered G2 with the 1-SE rule + the n_val guard** at full tier — closes the
   one ugly result in the dissection with a pre-registered, not post-hoc, protocol.
2. **A BE-KAN hybrid** — scene shows the interface can beat the full KAN; mediamill shows
   depth is everything. A hybrid (spline interface + shallow spline trunk) may dominate both
   at lower cost; it is a cheap architecture sweep under the existing harness.
3. **Mechanistically explain the depth mechanism** — per-layer alignment/rank probes,
   LayerNorm ablations, and a toy model where a spline composition provably contracts
   augmentations a linear one cannot.
4. **Larger dense high-L datasets** — to test whether the depth mechanism scales beyond
   mediamill (e.g. higgs/covertype for dense scale; eurlex/delicious-XL for label scale).
5. **Curvature scheduling beyond constant** was refuted (F3); the open scheduling question
   is whether *adapting λ to validation mass* (not to training step) helps.

## What should be tested next, concretely

- Re-run G2 (5 datasets) with selection = 1-SE and λ-sweep gated on n_val ≥ 2000; pre-register.
- Full-tier BE-KAN hybrid vs KAN vs BE-MLP on mediamill + bibtex + scene.
- Stage-wise dissection on 2–3 more high-L datasets to confirm "depth adds information" is
  general, not mediamill/enron-specific.
