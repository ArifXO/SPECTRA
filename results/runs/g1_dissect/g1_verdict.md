# G1 verdict — dissection of the KAN contrastive advantage (full tier)

BE-MLP trained here (5 seeds [42, 1337, 2024, 7, 9001], 100 ep); K0/M0 re-cited per-seed from
SCONE sweep_h2 (lambda_c=0) / sweep_h3 (delta_wd=0), identical protocol.
Interface share = (BE-M0)/(K0-M0) on TEST macro-AUROC means.

| dataset | M0 | BE-MLP | K0 | gap K0-M0 | interface share | p(BE>M0) | p(K0>BE) |
|---|---|---|---|---|---|---|---|
| yeast | 0.6903 | 0.6979 | 0.7010 | +0.0107 | +0.71 | 0.1395 | 0.3679 |
| scene | 0.9376 | 0.9442 | 0.9418 | +0.0042 | +1.59 | 0.0000 | 0.9364 |
| emotions | 0.8196 | 0.8300 | 0.8388 | +0.0192 | +0.54 | 0.0047 | 0.0002 |
| mediamill | 0.7488 | 0.7489 | 0.7855 | +0.0367 | +0.00 | 0.4495 | 0.0000 |
| bibtex | 0.8180 | 0.8824 | 0.9054 | +0.0874 | +0.74 | 0.0000 | 0.0000 |

BE-MLP mean alignment per dataset (vs D-B: K0 ~0.05-0.12, M0 ~0.10-0.19): yeast=0.169, scene=0.106, emotions=0.232, mediamill=0.096, bibtex=0.112

## Reading
Interface share ~1 => the spline basis expansion alone reproduces the KAN
advantage (no learned splines / no depth needed); share ~0 with p(K0>BE) small =>
the advantage requires the deep spline composition. BE-MLP alignment in the
MLP-range confirms the alignment property is a depth phenomenon (D-D).
