"""Shared constants: action space and latent customer segments."""

from __future__ import annotations

ACTION_NAMES: tuple[str, str, str] = ("hold_limit", "cli_plus_15pct", "promo_apr_6m")
A_HOLD, A_CLI, A_PROMO = 0, 1, 2
N_ACTIONS = 3

# Latent behavioural segments. Never observed by the modelling pipeline (ground truth only).
SEGMENT_NAMES: tuple[str, ...] = (
    "transactor",       # pays in full, high spend, low interest sensitivity
    "revolver",         # carries balance, earns interest
    "fragile",          # credit-hungry, high default response to extra headroom
    "opportunistic",    # balance-maximising, fraud / abuse prone
    "household_member", # shares a spending budget with another cardholder (spillover)
)
SEG_PROBS: tuple[float, ...] = (0.30, 0.32, 0.20, 0.10, 0.08)
