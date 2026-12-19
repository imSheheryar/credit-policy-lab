"""Calibrate the semi-synthetic simulator to the UCI "Default of Credit Card Clients" panel.

Source: Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive
accuracy of probability of default of credit card clients. Expert Systems with Applications, 36(2).
UCI ML Repository ID 350 (https://archive.ics.uci.edu/dataset/350).

The real dataset provides 30,000 Taiwanese cardholders with six months of billing, payment and
delinquency history. We extract empirical quantiles of credit limit, age, utilization, payment
behaviour and default-by-delinquency-status, and the simulator samples from these quantiles.
Monetary amounts are converted from NT$ to USD at NT$30 = US$1 and documented as such.
"""

from __future__ import annotations

import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

UCI_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
NTD_PER_USD = 30.0
QUANTILE_GRID = np.linspace(0.0, 1.0, 51)


def download_uci(target: Path) -> Path:
    """Download the UCI xls file (once) and return its path."""
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = urllib.request.urlopen(UCI_URL, timeout=120).read()  # noqa: S310
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        name = zf.namelist()[0]
        target.write_bytes(zf.read(name))
    return target


def load_uci(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, header=1)
    df = df.rename(columns={"ID": "id", "default payment next month": "default"})
    return df


def _qs(x: np.ndarray, grid: np.ndarray = QUANTILE_GRID) -> list[float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return [float(v) for v in np.quantile(x, grid)]


def build_calibration(path: Path) -> dict:
    df = load_uci(path)
    limit_usd = df["LIMIT_BAL"] / NTD_PER_USD
    bill = df[[f"BILL_AMT{i}" for i in range(1, 7)]].values.astype(float)
    pay = df[[f"PAY_AMT{i}" for i in range(1, 7)]].values.astype(float)
    util = np.clip(bill / np.maximum(df["LIMIT_BAL"].values[:, None], 1), -0.05, 1.3)
    pay_ratio = np.where(bill > 0, pay / np.maximum(bill, 1), np.nan)
    full_pay = (pay >= bill) & (bill > 0)

    dpd_cols = [f"PAY_{i}" for i in ["0", "2", "3", "4", "5", "6"]]
    ever_dpd = (df[dpd_cols] >= 1).any(axis=1)
    default_by_dpd = (
        df.groupby(ever_dpd)["default"].mean().rename({False: "never_dpd", True: "ever_dpd"}).to_dict()
    )
    # default probability by the most recent payment status (PAY_0)
    pay0 = df["PAY_0"].clip(-2, 4)
    default_by_pay0 = df.groupby(pay0)["default"].mean().to_dict()

    calib = {
        "source": "UCI Default of Credit Card Clients (Yeh & Lien, 2009), 30k cardholders",
        "ntd_per_usd": NTD_PER_USD,
        "n_cardholders": int(len(df)),
        "default_rate": float(df["default"].mean()),
        "default_by_ever_dpd": {str(k): float(v) for k, v in default_by_dpd.items()},
        "default_by_pay0": {str(int(k)): float(v) for k, v in default_by_pay0.items()},
        "quantile_grid": QUANTILE_GRID.tolist(),
        "credit_limit_usd_q": _qs(limit_usd),
        "age_q": _qs(df["AGE"]),
        "utilization_q": _qs(util),
        "payment_ratio_q": _qs(pay_ratio[np.isfinite(pay_ratio)]),
        "payment_to_limit_q": _qs((pay / np.maximum(df["LIMIT_BAL"].values[:, None], 1))[np.isfinite(pay)]),
        "full_payment_share": float(full_pay.mean()),
        "sex_male_share": float((df["SEX"] == 1).mean()),
        "education_mix": df["EDUCATION"].clip(1, 4).value_counts(normalize=True).to_dict(),
    }
    calib["education_mix"] = {str(int(k)): float(v) for k, v in calib["education_mix"].items()}
    return calib


def load_calibration(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def sample_quantiles(rng: np.random.Generator, q: list[float], size: int | None = None, grid=None) -> np.ndarray:
    """Inverse-CDF sampling from an empirical quantile function (linear interpolation)."""
    grid = np.asarray(grid if grid is not None else QUANTILE_GRID, dtype=float)
    u = rng.uniform(0, 1, size=size)
    return np.interp(u, grid, np.asarray(q, dtype=float))


if __name__ == "__main__":
    from credit_policy_lab.config import load_config

    cfg = load_config()
    from credit_policy_lab.config import ROOT

    src = download_uci(ROOT / cfg.raw["paths"]["uci_raw"])
    calib = build_calibration(Path(src))
    cfg.calibration_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cfg.calibration_path, "w") as f:
        json.dump(calib, f, indent=2)
    print(json.dumps({k: v for k, v in calib.items() if not k.endswith("_q")}, indent=2))
