"""R1: every KAN result pairs with a parameter-matched MLP twin (±15%).

The MLP encoder width is solved per dataset so TOTAL params (encoder + head) match the
KAN system; the MLP head is a fixed Linear(128 -> 64), so the encoder width is the only
free variable. Run `python -m src.utils.param_count` to print + write param_count.txt.
"""
from __future__ import annotations

import json
from pathlib import Path

from torch import nn

from src.models.encoder import KANEncoder, MLPEncoder
from src.models.head import KANHead, MLPHead

REPO_ROOT = Path(__file__).resolve().parents[2]
R1_TOLERANCE = 0.15


def count_params(*modules: nn.Module) -> int:
    return sum(p.numel() for m in modules for p in m.parameters() if p.requires_grad)


def solve_mlp_width(in_dim: int, kan_total: int, hidden_dim: int = 128, out_dim: int = 64) -> int:
    """Width w such that MLP(in->w->hidden) + Linear(hidden->out) totals ~= kan_total.

    MLP params: w*(in_dim + 1) + hidden*(w + 1) + out*(hidden + 1)
              = w*(in_dim + hidden + 1) + hidden + out*(hidden + 1).
    """
    fixed = hidden_dim + out_dim * (hidden_dim + 1)
    w = round((kan_total - fixed) / (in_dim + hidden_dim + 1))
    if w < 1:
        raise ValueError(f"R1 width solver got non-positive width {w} for in_dim={in_dim}")
    return w


def build_twins(in_dim: int, encoder_cfg: dict | None = None):
    """(kan_enc, kan_head, mlp_enc, mlp_head) with the R1 parity assert applied."""
    cfg = {"grid_size": 5, "spline_order": 3, "grid_range": (-2.0, 2.0), "use_layer_norm": True}
    cfg.update(encoder_cfg or {})
    kan_enc = KANEncoder(in_dim, hidden_dim=128, **cfg)
    kan_head = KANHead(128, 64, **cfg)
    kan_total = count_params(kan_enc, kan_head)

    width = solve_mlp_width(in_dim, kan_total)
    mlp_enc = MLPEncoder(in_dim, width=width, hidden_dim=128, use_layer_norm=cfg["use_layer_norm"])
    mlp_head = MLPHead(128, 64, use_layer_norm=cfg["use_layer_norm"])
    mlp_total = count_params(mlp_enc, mlp_head)

    rel = abs(mlp_total - kan_total) / kan_total
    if rel > R1_TOLERANCE:
        raise ValueError(
            f"R1 violation: KAN {kan_total} vs MLP {mlp_total} params "
            f"({rel:.1%} > {R1_TOLERANCE:.0%}) at in_dim={in_dim}"
        )
    return kan_enc, kan_head, mlp_enc, mlp_head


def parity_table() -> str:
    """5-dataset parity table from data/prevalence/*.json dims; ascii-safe."""
    prev_dir = REPO_ROOT / "data" / "prevalence"
    header = f"{'dataset':<10} {'in_dim':>7} {'KAN params':>11} {'MLP params':>11} {'MLP width':>10} {'rel diff':>9}"
    lines = [header, "-" * len(header)]
    for path in sorted(prev_dir.glob("*.json")):
        in_dim = json.loads(path.read_text(encoding="utf-8"))["n_features"]
        kan_enc, kan_head, mlp_enc, mlp_head = build_twins(in_dim)
        kan_total = count_params(kan_enc, kan_head)
        mlp_total = count_params(mlp_enc, mlp_head)
        width = mlp_enc.fc0.out_features
        rel = abs(mlp_total - kan_total) / kan_total
        lines.append(
            f"{path.stem:<10} {in_dim:>7} {kan_total:>11} {mlp_total:>11} {width:>10} {rel:>9.4%}"
        )
    return "\n".join(lines)


def main() -> None:
    table = parity_table()
    (REPO_ROOT / "param_count.txt").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
