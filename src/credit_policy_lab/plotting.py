"""Shared matplotlib style and save helpers for consistent, publication-quality figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

ACTION_COLORS = {"hold_limit": "#6b7280", "cli_plus_15pct": "#2563eb", "promo_apr_6m": "#d97706"}
POLICY_COLORS = ["#9ca3af", "#60a5fa", "#2563eb", "#7c3aed", "#059669", "#d97706"]
SEGMENT_COLORS = {
    "transactor": "#059669",
    "revolver": "#2563eb",
    "fragile": "#dc2626",
    "opportunistic": "#9333ea",
    "household_member": "#d97706",
}


def style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.titleweight": "bold",
            "axes.titlesize": 11,
            "legend.frameon": False,
        }
    )


def save(fig: plt.Figure, path: Path, tight: bool = True) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path
