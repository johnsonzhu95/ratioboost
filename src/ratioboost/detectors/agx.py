"""AGX: concept-partitioned, theory-monotone boosting.

Re-implementation of Chen, Han, Zhang and Yang, "Exact concept-level explanations for early
detection of financial misstatements", https://doi.org/10.61784/ejst4162.

78 inputs (28 Compustat items, 14 ratios of Dechow et al. and 36 accounting features) are assigned
to ten concepts. Every tree splits on the features of one concept only, so the log-odds are a sum
of concept functions and the concept attributions are exact. Fourteen features carry monotone
constraints. The score averages the log-odds of ten bags with five negatives per positive.

Definitions that the paper leaves to the implementation: return on assets is ``ni / at``; the
earnings yield uses ``ib``; leverage is ``lt / at``; the leverage index follows Beneish (1999) with
``(dltt + lct) / at``; denominators below 0.001 (in millions) give missing values; all LightGBM
parameters not mentioned in the paper keep their defaults.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..panel import Panel
from .base import Detector

CONCEPTS: dict[str, tuple[str, ...]] = {
    "accruals": ("dch_wc", "ch_rsst", "noa"),
    "revenue": tuple("dch_rec ch_cs dsri sgi abnormal_rect rect/at rect/sale sale rect".split()),
    "costs": tuple(
        "dch_inv ch_cm gmi abnormal_invt invt/at invt/cogs gross_margin cogs invt".split()
    ),
    "asset_quality": tuple("soft_assets aqi dpi ppegt/at ivao/at dp ppegt ivao".split()),
    "performance": tuple("ch_roa ch_fcf roa EBIT reoa ib ni re txt txt/at".split()),
    "financing": tuple(
        "issue raised/at sstk dltis leverage lvgi debt/at xint/debt xint dltt dlc lt pstk".split()
    ),
    "liquidity": tuple(
        "current_ratio che/at change_che/at ap/cogs abnormal_ap act lct che ivst ap txp".split()
    ),
    "market": tuple("bm earnings_yield sales_yield log_mv prcc_f csho".split()),
    "articulation": tuple(
        "clean_surplus equity_residual debt_residual tax_residual balance_residual".split()
    ),
    "size": ("log_at", "log_sale", "at", "ceq"),
}
FEATURES = tuple(f for members in CONCEPTS.values() for f in members)
INCREASING = tuple(
    """
    dch_wc ch_rsst dch_rec dch_inv soft_assets ch_cs issue dsri gmi aqi sgi
    abnormal_rect abnormal_invt
    """.split()
)
DECREASING = ("ch_roa",)
SMALLEST_DENOMINATOR = 1e-3


class AGX(Detector):
    def __init__(
        self,
        n_bags: int = 10,
        negative_ratio: int = 5,
        n_rounds: int = 400,
        learning_rate: float = 0.03,
        num_leaves: int = 7,
        n_background: int = 2000,
    ) -> None:
        self.n_bags = n_bags
        self.negative_ratio = negative_ratio
        self.n_rounds = n_rounds
        self.n_background = n_background
        position = {f: i for i, f in enumerate(FEATURES)}
        signs = {**dict.fromkeys(INCREASING, 1), **dict.fromkeys(DECREASING, -1)}
        self.params = {
            "objective": "binary",
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
            "interaction_constraints": [[position[f] for f in m] for m in CONCEPTS.values()],
            "monotone_constraints": [signs.get(f, 0) for f in FEATURES],
            "monotone_constraints_method": "intermediate",
            "num_threads": 1,
            "verbose": -1,
        }

    def build_inputs(self, panel: Panel, seed: int = 0, refit: bool = True) -> np.ndarray:
        return accounting_features(panel)[list(FEATURES)].to_numpy(dtype=np.float32)

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> list[lgb.Booster]:
        rng = np.random.default_rng(1000 + seed)
        positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        size = min(self.negative_ratio * len(positive), len(negative))
        bags = []
        for bag in range(self.n_bags):
            rows = np.concatenate([positive, rng.choice(negative, size, replace=False)])
            data = lgb.Dataset(X[rows], y[rows], params={"verbose": -1})
            bags.append(lgb.train({**self.params, "seed": 100 * seed + bag}, data, self.n_rounds))
        return bags

    def score(self, model: list[lgb.Booster], X: np.ndarray) -> np.ndarray:
        return np.mean([b.predict(X, raw_score=True) for b in model], axis=0)

    def concept_attributions(
        self, model: list[lgb.Booster], X: np.ndarray, background: np.ndarray
    ) -> pd.DataFrame:
        """Exact concept attributions relative to the mean over a background sample."""

        def per_concept(rows: np.ndarray) -> np.ndarray:
            phi = np.mean([b.predict(rows, pred_contrib=True)[:, :-1] for b in model], axis=0)
            edges = np.cumsum([0, *map(len, CONCEPTS.values())])
            sums = [phi[:, a:b].sum(axis=1) for a, b in pairwise(edges)]
            return np.column_stack(sums)

        values = per_concept(X) - per_concept(background).mean(axis=0)
        return pd.DataFrame(values, columns=list(CONCEPTS))

    def global_importance(
        self, models: list[Any], panel: Panel, train: np.ndarray, test: np.ndarray
    ) -> pd.Series:
        X = self.build_inputs(panel)
        rng = np.random.default_rng(int(panel.time[test[0]]))
        background = X[rng.choice(train, min(self.n_background, len(train)), replace=False)]
        parts = [self.concept_attributions(m, X[test], background) for m in models]
        return (sum(parts) / len(parts)).abs().mean()


def accounting_features(panel: Panel) -> pd.DataFrame:
    """The 78 AGX inputs, computed from the statements of two consecutive years."""
    now = {c: panel.item(c) for c in panel.schema.raw}
    before = {c: panel.lag(v) for c, v in now.items()}
    change = {c: now[c] - before[c] for c in now}
    ratios = {c: panel.item(c) for c in panel.schema.ratios}
    at, sale, cogs = now["at"], now["sale"], now["cogs"]
    average = (at + before["at"]) / 2
    value = now["csho"] * now["prcc_f"]
    debt = now["dltt"] + now["dlc"]
    margin = _divide(sale - cogs, sale)
    margin_before = _divide(before["sale"] - before["cogs"], before["sale"])

    def abnormal(account: str, driver: str) -> np.ndarray:
        """Growth of an account that prior turnover does not explain."""
        turnover = _divide(before[account], before[driver])
        return _divide(change[account], average) - turnover * _divide(change[driver], average)

    def index(ratio: np.ndarray, ratio_before: np.ndarray) -> np.ndarray:
        return _divide(ratio, ratio_before)

    both_positive = (margin > 0) & (margin_before > 0)
    new = {
        "noa": _divide((at - now["che"]) - (now["lt"] - debt), before["at"]),
        "clean_surplus": _divide(change["re"] - now["ni"], average),
        "equity_residual": _divide(change["ceq"] - now["ni"] - now["sstk"], average),
        "debt_residual": _divide(change["dltt"] + change["dlc"] - now["dltis"], average),
        "tax_residual": _divide(now["txt"] - change["txp"], average),
        "balance_residual": _divide(at - now["lt"] - now["ceq"] - now["pstk"], at),
        "abnormal_rect": abnormal("rect", "sale"),
        "abnormal_invt": abnormal("invt", "cogs"),
        "abnormal_ap": abnormal("ap", "cogs"),
        "dsri": index(_divide(now["rect"], sale), _divide(before["rect"], before["sale"])),
        "gmi": np.where(both_positive, _divide(margin_before, margin), np.nan),
        "aqi": index(ratios["soft_assets"], panel.lag(ratios["soft_assets"])),
        "sgi": index(sale, before["sale"]),
        "lvgi": index(
            _divide(now["dltt"] + now["lct"], at),
            _divide(before["dltt"] + before["lct"], before["at"]),
        ),
        "change_che/at": _divide(now["che"], at) - _divide(before["che"], before["at"]),
        "gross_margin": margin,
        "roa": _divide(now["ni"], at),
        "raised/at": _divide(now["sstk"] + now["dltis"], at),
        "leverage": _divide(now["lt"], at),
        "debt/at": _divide(debt, at),
        "xint/debt": _divide(now["xint"], debt),
        "current_ratio": _divide(now["act"], now["lct"]),
        "earnings_yield": _divide(now["ib"], value),
        "sales_yield": _divide(sale, value),
        "log_mv": _log(value),
        "log_at": _log(at),
        "log_sale": _log(sale),
    }
    for pair in (
        "rect/at",
        "rect/sale",
        "invt/at",
        "invt/cogs",
        "ppegt/at",
        "ivao/at",
        "txt/at",
        "che/at",
        "ap/cogs",
    ):
        a, b = pair.split("/")
        new[pair] = _divide(now[a], now[b])
    return pd.DataFrame({**now, **ratios, **new}).replace([np.inf, -np.inf], np.nan)


def _divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    usable = np.isfinite(denominator) & ~(denominator < SMALLEST_DENOMINATOR)
    with np.errstate(all="ignore"):
        return np.where(usable, numerator / np.where(usable, denominator, 1.0), np.nan)


def _log(x: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        return np.log(np.where(x > 0, x, np.nan))
