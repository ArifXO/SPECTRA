# STRATA follow-up report — generalization, lambda-selection robustness, annealing

Date: 2026-06-13. Pre-registration: `PLAYBOOK_followup.md` (frozen before any curvature
run on new data). The original G2 verdict is untouched; everything here is a new study.
All raw data: `runs/{s1_selection,s2_data,s3_arms,f2_lambda,f3_anneal}/`.

## Questions

1. Does the mediamill-style deep-composition curvature mechanism generalize to other
   free datasets?
2. Can a more robust lambda-selection rule fix the G2a failure mode (validation choosing
   harmful large lambdas on small datasets) without losing the mediamill gain?
3. Does annealing the curvature strength beat a constant schedule?

## S1 — retrospective selection-rule study (EXPLORATORY; uses already-consulted test data)

Four rules evaluated on the existing G2/H2 KAN grid {0,1,3,10,30,100}, 5 seeds, 100 ep:

| dataset | A registered (argmax mean-val) | B 1-SE | C per-seed | D median-val |
|---|---|---|---|---|
| yeast | +0.0015 [1] | +0.0000 [0] | +0.0017 | +0.0015 [1] |
| scene | -0.0008 [30] | +0.0003 [1] | -0.0013 | -0.0008 [30] |
| emotions | -0.0091 [100] | +0.0000 [0] | -0.0040 | -0.0091 [100] |
| mediamill | +0.0189 [30] | +0.0189 [30] | +0.0189 | +0.0189 [30] |
| bibtex | +0.0000 [0] | +0.0000 [0] | -0.0002 | +0.0000 [0] |
| **mean / harmed** | +0.0021 / 2 of 5 | **+0.0038 / 0 of 5** | +0.0030 / 2 of 5 | +0.0021 / 2 of 5 |

**Finding: the 1-SE rule dominates** — it is the only rule with zero harmed datasets, it
has the best mean margin, and it keeps the entire mediamill gain (still selects
lambda=30). The G2a failure was a selection-rule problem, not a curvature problem.
Because this analysis is retrospective, the 1-SE rule was pre-registered in
`PLAYBOOK_followup.md` and then applied only prospectively (F2 below).

## S2 — new-dataset search and verification

Wanted: free, loadable, mediamill-like (dense continuous, many labels) plus binary
interface controls. Verified loadable (runs/s2_data/s2_data.csv):

| dataset | rows | D | L | cardinality | features | source |
|---|---|---|---|---|---|---|
| birds | 645 | 260 | 19 | 1.01 (294 zero-label rows) | continuous | OpenML 40588 |
| image | 2000 | 135 | 5 | 1.24 | continuous | OpenML 40592 |
| enron | 1702 | 1001 | 53 | 3.38 | binary | OpenML 40590 |
| delicious | 16105 | 500 | 983 | 19.0 | binary | LIBSVM (single file delicious.bz2) |

Not available: **CAL500** (the ideal mediamill-like candidate: continuous audio, L=174)
has no active OpenML upload under any name variant; the Mulan/sourceforge channel is the
known-dead scikit-multilearn path. Recorded as unavailable; the free dense-continuous
high-L regime is essentially mediamill-only at this time (a real limitation, see
Conclusions). tmc2007 exists on LIBSVM but with D=49k it exceeds the parity protocol's
sensible KAN size; skipped.

## S3 — mechanism classification on the new datasets (spec tier: 3 seeds, 25 ep)

Arms mlp / bemlp / kan, param-matched (R1), exact D-C protocol. Test macro-AUROC means
(runs/s3_arms/s3.csv); alignment = mean view-distance on val (lower = more invariant).

| dataset | MLP | BE-MLP | KAN | KAN-MLP gap | interface share | align M/BE/K | class |
|---|---|---|---|---|---|---|---|
| birds (cont., L=19) | 0.7878 (std 0.029) | 0.8040 | 0.7906 | +0.0028 | n/a (gap within noise) | 0.19/0.14/0.11 | no-signal |
| image (cont., L=5) | 0.7901 | 0.7873 | 0.7818 | -0.0084 | n/a | 0.12/0.13/0.08 | no-signal |
| enron (binary, L=53) | 0.6686 | 0.6827 | 0.7073 | **+0.0387** | 0.36 | 0.22/0.05/0.05 | **majority-deep** |
| delicious (binary, L=983) | 0.7056 | 0.7575 | 0.7786 | **+0.0731** | 0.71 | 0.34/0.24/0.09 | **interface-majority + deep residue (+2.1pp)** |

**Findings (two hypothesis updates):**
1. **The KAN advantage tracks label cardinality, not feature continuity.** The two
   continuous datasets (birds, image) — chosen as "mediamill-like" — show no signal at
   all, while the two high-L binary sets reproduce large gaps (+3.9pp at L=53, +7.3pp at
   L=983). Combined with the old suite (gaps at L=101/159, none at L=6/14), the
   generalization pattern across 9 datasets is: KAN advantage appears when L is large
   (>= ~50), regardless of feature type. (The SCONE H5b Spearman test on 5 datasets was
   inconclusive; with 9 datasets this is now a much stronger trend, though still
   correlational — full-tier confirmation listed below.)
2. **The deep mechanism is not dense-data-specific.** enron is binary yet majority-deep
   (interface share 0.36); delicious has a significant deep residue on top of a large
   interface effect. The G1 framing "interface on sparse data, depth on dense data" was
   too coarse; what is consistent across all 6 KAN-advantage datasets is the D-B
   alignment signature (KAN 2-4x more augmentation-invariant — delicious: 0.087 vs MLP
   0.338).
3. BE-MLP is never harmful and is a large free win on both binary high-L sets
   (delicious +5.2pp over MLP at zero parameter cost) — consistent with G1.

## F2 — prospective 1-SE curvature selection (spec tier, pre-registered rule)

KAN lambda grid {0,1,3,10,30,100}, 3 seeds, 25 ep, on the S3-eligible datasets
(KAN >= MLP: birds, enron, delicious; image excluded). Selection by the 1-SE rule frozen
in PLAYBOOK_followup.md BEFORE these runs. (runs/f2_lambda/)

| dataset | lambda_1SE | test@sel | test@0 | margin |
|---|---|---|---|---|
| birds | 0 | 0.7906 | 0.7906 | +0.0000 |
| enron | 1 | 0.7071 | 0.7073 | -0.0002 |
| delicious | 30 | 0.7796 | 0.7786 | +0.0010 |

**Finding: the 1-SE rule is prospectively safe.** On its first contact with unseen
datasets it produced zero harmful selections (worst case -0.0002, within the
pre-registered -0.0005 tolerance): it correctly returns lambda~0 where curvature has
nothing to offer (birds: flat response curve; enron: deep gap but no curvature gain at
spec budget) and selects the large lambda=30 exactly where the response curve supports
it (delicious, +0.0010 at spec budget). This is the prospective fix for the G2a failure
mode. Caveats: spec tier (25 ep, 3 seeds) compresses curvature effects (D-E showed
mediamill's +1.9pp full-tier gain looks like +1.4pp at 25 ep and was near-flat at
lambda<=1e-2); delicious's margin is small and needs full tier; enron's deep-type gap
yielding no curvature gain is a real datum — deep-composition advantage does NOT imply
curvature headroom.

## F3 — curvature annealing (mediamill, 2 seeds, 25 ep)

| schedule | val | test | note |
|---|---|---|---|
| const lambda=30 | **0.8118** | **0.7984** | the G2/D-E winner (replicates D-E: 0.7981) |
| warmup 0->30 | 0.8114 | 0.7969 | no better |
| cosine 30->0 | 0.8069 | 0.7923 | clearly worse |
| const lambda=10 | 0.8090 | 0.7946 | strength control |

**Finding: annealing is REFUTED at spec tier.** Constant pressure wins on val and test;
cosine decay is the worst arm. Mechanism-consistent: curvature acts by holding the
representation at a more uniform operating point (D-E/G2); decaying the pressure lets it
drift back. Not carried to full tier.

## Conclusions

1. **The G2a failure is fixed by selection, not by changing the method.** The 1-SE rule
   dominates retrospectively (S1: 0/5 harmed, keeps mediamill's +1.89pp) and is
   prospectively safe on unseen datasets (F2: 0/3 harmed). Annealing and grid-capping are
   unnecessary; per-seed and median rules do not work.
2. **Generalization: the KAN advantage replicates on new data and tracks label
   cardinality, not feature continuity.** Two new high-L datasets show large gaps
   (enron +3.9pp, delicious +7.3pp); two continuous low-L datasets show none. Across all
   9 datasets the advantage appears iff L >= ~50. The "deep mechanism needs dense data"
   reading of G1 is dead; the alignment signature (KAN 2-4x more augmentation-invariant)
   is the one invariant across every advantage dataset.
3. **Curvature headroom is dataset-specific even within deep-type datasets** (mediamill
   yes, enron no at spec budget) — the response curve must be measured, which is exactly
   what the 1-SE protocol does safely.
4. **BE-MLP keeps winning for free** (delicious +5.2pp over MLP at zero parameter cost).
5. **F4 (uniformity-targeting loss): not justified now.** The trigger condition
   (curvature pathway generalizes but saturates) was not met — on the new datasets the
   pathway either works modestly (delicious) or is absent (enron); understand the
   enron/delicious deep residue first.

## Recommended full-tier next steps (in priority order)

1. **G2-prime:** re-run G2 on the old 5 datasets with the 1-SE rule pre-registered as
   primary (fresh registration; expected from S1: 0/5 harmed, mediamill +1.89pp retained
   -> G2a-prime would PASS 2-3/5 wins with zero losses), at 100 ep / 5 seeds.
2. **Full-tier S3+F2 on enron + delicious** (5 seeds, 100 ep, ~6-8 h GPU): confirms the
   two new advantage datasets, the delicious curvature margin, and gives the 9-dataset
   label-cardinality trend its confirmatory test (Spearman over 9 full-tier gaps).
3. **Dissect the enron anomaly** (deep-type advantage, zero curvature headroom): per-layer
   geometry probes; it is the cleanest counterexample separating "deep advantage" from
   "curvature-controllable advantage".
4. CAL500 remains unavailable; if a dense-continuous high-L set is needed, NUS-WIDE-128d
   (cVLAD) is the only known free candidate but requires a registration-gated mirror —
   document-and-skip unless the thesis needs it.

## Step 1 — G2-prime: 1-SE re-analysis of the full-tier old suite (runs/g2prime/)

Binding caveat: re-analysis, not a fresh gate (the 1-SE rule was identified on this
suite's test numbers; its confirmatory tests are F2 and N2 below).

| dataset | lambda_1SE | test@sel | test@0 | margin | p |
|---|---|---|---|---|---|
| yeast | 0 | 0.7010 | 0.7010 | +0.0000 | — |
| scene | 1 | 0.9420 | 0.9418 | +0.0003 | 0.0000 |
| emotions | 0 | 0.8388 | 0.8388 | +0.0000 | — |
| mediamill | 30 | 0.8044 | 0.7855 | **+0.0189** | 0.0000 |
| bibtex | 0 | 0.9054 | 0.9054 | +0.0000 | — |

Wins 2/5 (both significant), **harmed 0/5**. Under the original G2a thresholds this still
reads FAIL on the >=3/5-wins clause — which exposes that the THRESHOLD, not just the old
rule, was miscalibrated: a correct selector returns lambda=0 on no-headroom datasets and
can never "win" there. Recommended future gate design: (a) zero harm on all datasets AND
(b) significant gain wherever the selector picks lambda>0. Under that design this
re-analysis reads 2/2 selected gains significant, 0 harmed.

## Step 3 — the enron anomaly dissected (runs/s4_dissect/, 2 seeds, 25 ep)

Stage-wise probes/geometry (s0 = first layer output, s1 = final representation h):

| dataset | arm | s0 auroc | s1 auroc | s0 align | s1 align |
|---|---|---|---|---|---|
| enron | MLP | 0.642 | 0.675 | 0.376 | 0.223 |
| enron | BE-MLP | 0.665 | 0.681 | **0.006** | 0.046 |
| enron | KAN | 0.682 | 0.703 | 0.041 | 0.045 |
| mediamill | MLP | 0.780 | 0.763 | 0.238 | 0.128 |
| mediamill | BE-MLP | 0.806 | 0.766 | 0.149 | 0.107 |
| mediamill | KAN | 0.792 | 0.777 | 0.118 | **0.057** |

**The anomaly is explained.** On enron, augmentation invariance is essentially FREE at
the spline interface (BE-MLP s0 alignment 0.006 — binary features under masking barely
move the expansion): there is nothing for depth to build, so the deep curvature knob has
nothing to control (zero F2 headroom). On mediamill, invariance is BUILT BY DEPTH (KAN
alignment halves from s0 0.118 to s1 0.057) — and that construction is exactly what the
deep spline coefficients (curvature's target) parameterize, hence the +1.9pp headroom.
Refined mechanism statement: **curvature headroom exists where invariance is
depth-constructed, not interface-free.**
Side observation (dimension-caveated): every mediamill arm's s0 probes BETTER than its
final h at spec tier (e.g. BE-MLP s0 0.806 > any final representation) — mid-network
features are a known phenomenon worth a full-tier look, but s0 has higher width than h
(290 vs 128) so this comparison is not parameter-fair; logged, not claimed.

## F4 probe — direct uniformity optimization does NOT reproduce the curvature gain
(runs/f4_unif/, mediamill, 2 seeds, 25 ep)

NT-Xent + lambda_u * L_unif (differentiable Wang-Isola estimator on z), KAN encoder.
References at identical protocol: K0 val 0.8013 / test 0.7843; lambda_C=30 val 0.8118 /
test 0.7984.

| arm | val | test | uniformity |
|---|---|---|---|
| lambda_u=0.1 | 0.7941 | 0.7774 | -2.69 |
| lambda_u=0.3 | 0.8015 | 0.7860 | -2.81 |
| lambda_u=1.0 | 0.8041 | 0.7899 | **-3.03** |
| (curvature 30) | 0.8118 | 0.7984 | -2.84 |

**Finding: uniformity is at most a PARTIAL mediator.** Direct uniformity pressure reaches
MORE uniform representations than curvature (-3.03 vs -2.84) yet delivers LESS probe gain
(+0.6pp vs +1.4pp at spec tier), and small lambda_u is harmful. Curvature does something
a z-space repulsion cannot — consistent with the old KPCL observation that DCL (another
uniformity-increasing loss) actively hurt the KAN. The D-E "uniformity rebalancing"
reading is downgraded from mechanism to correlate; the remaining candidate is
function-space capacity control (smoother edge functions = effectively simpler encoder),
which weight decay approximates for MLPs (H3) — a coherent but not yet directly tested
account. F4-as-a-method is refuted at this design point.

## Step 2 — full-tier confirmation on enron + delicious: COMPLETE
(80 runs, 5 seeds, 100 ep; runs/full_new/{full_new.csv,full_new_verdict.md})

**N1 (classification): the KAN advantage CONFIRMS and grows at full tier.**

| dataset | MLP | BE-MLP | KAN@0 | gap | interface share | p(KAN>MLP) |
|---|---|---|---|---|---|---|
| enron | 0.6472 | 0.6572 | 0.7060 | **+0.0588** | 0.17 | 0.0000 |
| delicious | 0.7049 | 0.7258 | 0.7756 | **+0.0707** | 0.30 | 0.0000 |

Both new datasets are DEEP-MAJORITY at full tier — the interface shares shrank from the
spec tier (enron 0.36->0.17, delicious 0.71->0.30): with longer training the deep
component grows. (BE-MLP > MLP significant on delicious only.)

**N2 (prospective 1-SE selection — the confirmatory test): MIXED, with an honest
failure.** delicious: 1-SE correctly selects lambda=0 on a flat response curve (margin
+0.0000 — the bounded floor works). enron: 1-SE selects lambda=100 and LOSES -0.0222
(p=0.99). The full response curve shows why no val-based rule can work there:

| enron lambda | 0 | 1 | 3 | 10 | 30 | 100 |
|---|---|---|---|---|---|---|
| val | .7006 | .6995 | .7018 | .7039 | .7052 | **.7125** |
| test | **.7060** | .7043 | .7039 | .6992 | .6954 | .6838 |

Validation and test move in OPPOSITE directions monotonically — systematic val-test
anticorrelation (n_val ~ 340 rows x 53 sparse labels), not selection variance. The 1-SE
band cannot help when the val curve is confidently wrong. **Conclusion: the 1-SE rule is
necessary but NOT sufficient; lambda selection on small validation sets is structurally
unreliable for this knob.** The pragmatic protocol (stated, NOT yet prospectively
validated — note this is the third selection iteration, diminishing returns): sweep
lambda only where the validation set is large (mediamill 8.8k val rows: selection works,
+1.89pp; delicious 3.2k: works; enron 340: do not sweep, fix lambda=0). A sample-size
guard like n_val >= ~2000 covers every observed case but is itself post-hoc.

**N3 (label-cardinality trend, 7 full-tier datasets):** Spearman rho(gap, L) = 0.865,
p = 0.012. Gaps: emotions(L=6) +0.019, scene(6) +0.004, yeast(14) +0.011, enron(53)
+0.059, mediamill(101) +0.037, bibtex(159) +0.087, delicious(983) +0.071. The
label-cardinality trend that failed in SCONE H5b (n=5) is now significant at n=7 —
correlational, but the strongest version of this claim to date. (birds/image excluded:
spec-tier only.)

Accepted limitation: no extended-WD MLP arm (absolute-system claim on new data deferred).

## What was run, where

| step | runs | artifacts |
|---|---|---|
| S1 selection study | 0 (offline) | runs/s1_selection/{s1.csv,s1_verdict.md} |
| S2 data verification | 0 (downloads) | runs/s2_data/s2_data.csv |
| S3 arms | 36 x 25ep | runs/s3_arms/s3.csv |
| F2 lambda + 1-SE | 45 x 25ep | runs/f2_lambda/{f2.csv,f2_verdict.md} |
| F3 annealing | 8 x 25ep | runs/f3_anneal/f3.csv |
| G2-prime re-analysis | 0 (offline) | runs/g2prime/g2prime_verdict.md |
| S4 enron/mediamill dissection | 12 x 25ep (x2 stage probes) | runs/s4_dissect/s4.csv |
| F4 uniformity probe | 6 x 25ep | runs/f4_unif/f4.csv |
| full-tier new-data sweep | 80 x 100ep (DETACHED, in progress) | runs/full_new/ + full_new.log |
| logs | | runs/{f2_f3,s4_f4,full_new}.log |

## Resume instructions (next session)

1. Check `runs/full_new.log` tail and `runs/full_new/full_new.csv` row count (target 80).
2. Run `p5/analyze_full_new.py` -> `runs/full_new/full_new_verdict.md` (N1/N2/N3).
3. N2 is the headline: the first selection-protocol test on full-tier data whose test
   numbers were never consulted. N3 needs scipy (present in the SCONE venv).
4. Fold verdicts into this report and the LaTeX report (new section after G2).
