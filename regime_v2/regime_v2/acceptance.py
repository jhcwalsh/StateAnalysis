"""Spec §8 acceptance tests: thresholds with rationale, and their evaluators.

History metrics are meant to be computed on walk-forward filtered labels in
run.py. The unit-test path computes them on full-sample filtered labels and
says so in the metric source column.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .nber import nber_flag
from .regimes import REGIMES, quadrant_labels, symmetric_means
from .trend import make_gap

THRESHOLDS = [
    dict(name="gfc_contraction_hmm", op=">=", value=0.7,
         rationale="Deepest post-war contraction; allows a 3-month lag in a 10-month window. Was 0.8 "
                   "until the annual-rate inflation gap (2026-10-31): year-on-year CPI was still ~5% "
                   "in Sep-Oct 2008, so those months read Stagflation, correctly on that definition"),
    dict(name="gfc_contraction_quadrants", op=">=", value=0.7,
         rationale="Same window, one extra month of slack for the hysteresis rule"),
    dict(name="covid_contraction_hmm", op=">=", value=0.5,
         rationale="4-month window; the May-June rebound is ambiguous by construction"),
    dict(name="inflation_2021_22_high_hmm", op=">=", value=0.9,
         rationale="Inflation was above every trend definition for the whole window"),
    dict(name="nber_low_growth_hmm", op=">=", value=0.9,
         rationale="Low growth must dominate recessions"),
    dict(name="non_nber_contraction_hmm", op="<=", value=0.10,
         rationale="Comparable to the false-positive rate of standard recession indicators"),
    dict(name="share_max_prob_gt_095", op="<=", value=0.75,
         rationale="Probabilities must move; prototype measured 0.45 filtered, 0.61 smoothed"),
    dict(name="emission_only_agreement", op=">=", value=0.95,
         rationale="D6: the HMM must be persistence over quadrants, not a relabelling"),
    dict(name="means_unmoved_maxabs", op="<=", value=1e-10,
         rationale="D6: fixed emission means must not move during the fit"),
    dict(name="min_transition_prob", op=">=", value=1e-3,
         rationale="No impossible transitions for the portfolio layer"),
    dict(name="trend_step_realtime_maxabs", op="<=", value=1e-10,
         rationale="Only the trend step can be exactly real-time"),
    dict(name="trunc_2015_agreement_hmm", op=">=", value=0.90,
         rationale="End-to-end real-time tolerance; prototype measured 0.93"),
    dict(name="trunc_2007_agreement_hmm", op=">=", value=0.80,
         rationale="Prototype measured 0.72; passes at 0.953 after the D3 drift fix"),
    dict(name="trunc_2015_agreement_quad", op=">=", value=0.90,
         rationale="Prototype measured 0.94"),
    dict(name="trunc_2007_agreement_quad", op=">=", value=0.80,
         rationale="Prototype measured 0.87"),
    dict(name="seed_invariance_disagreements", op="<=", value=0,
         rationale="Same labels for seeds 0, 1, 2"),
]
REPORT_ONLY = ["filtered_vs_smoothed_agreement",
               # Stage 5-6 asset-layer diagnostics: reported, never thresholds (spec §6 Stage 6)
               "pit_sharpe", "oracle_sharpe", "insample_sharpe", "label_lookahead", "moment_lookahead",
               "growth_share_6040", "backtest_placebo_pct",
               # benchmarks that make the three rows above readable on their own
               "static_6040_sharpe", "pit_sharpe_10bp", "growth_share_6040_r2",
               # the same diagnostics for the constrained optimisers (spec §6 Stage 6): the
               # long-short optimiser is the most fragile component, so its look-ahead is
               # reported beside a long-only and a no-expected-returns version of the same idea
               "pit_longonly_sharpe", "pit_riskparity_sharpe", "longonly_moment_lookahead",
               "longonly_label_lookahead", "longonly_placebo_pct",
               # real-time-vintage comparator (spec 2026-09-25): reported beside the published label
               "rt_vintage_agreement", "rt_vintage_agreement_reconstructed", "rt_vintage_agreement_published",
               "rt_growth_gap_corr", "rt_inflation_gap_corr", "rt_pit_sharpe", "rt_pit_longonly_sharpe"]

# A report-only number is only meaningful next to what it should be compared with.
# These rows carry that comparison in the table itself, so acceptance.csv can be read
# without the spec at hand.
REPORT_RATIONALE = {
    "backtest_placebo_pct":
        "percentile of the real PIT Sharpe among label shuffles; below 50 means the real labels "
        "underperform the median shuffle",
    "longonly_placebo_pct":
        "percentile of the real long-only PIT Sharpe among the same label shuffles; the null median "
        "is what long-only mean-variance earns on this universe with labels that carry nothing",
    "growth_share_6040":
        "share of the 60/40 regression R2 (see growth_share_6040_r2); meaningless when that R2 is "
        "near zero",
    "pit_sharpe":
        "achievable point-in-time Sharpe; compare static_6040_sharpe",
    "pit_longonly_sharpe":
        "achievable long-only point-in-time Sharpe; compare pit_sharpe and static_6040_sharpe",
    "pit_riskparity_sharpe":
        "regime-conditional risk parity, no expected returns used; compare static_6040_sharpe",
    "rt_vintage_agreement":
        "share of months 1999-07 on where the label from the vintage available at the time equals the "
        "published final-vintage walk-forward label; see rt_vintage_agreement_reconstructed / _published",
    "rt_pit_sharpe":
        "PIT max-Sharpe on the real-time-vintage label over the same window; compare pit_sharpe and static_6040_sharpe",
    "rt_pit_longonly_sharpe":
        "long-only PIT on the real-time-vintage label; compare pit_longonly_sharpe and static_6040_sharpe",
}
REPORT_DEFAULT_RATIONALE = "Reported, no threshold (spec §8)"

# Declared failures: reported in every table and in summary.json, but they do not
# block publishing. Each entry needs a reason; removing one is a spec §10 decision.
KNOWN_FAILURES = {
    "non_nber_contraction_hmm": (
        "Contraction means below-trend growth AND below-trend inflation, not NBER recession. "
        "The 0.10 threshold was set on the prototype, whose demeaned diffusion index carried a "
        "sample-dependent inflation offset (fixed 2026-09-04). With the drift removed, 1991-93, "
        "1986 and 2024-26 read as Contraction: 0.233 on walk-forward labels and 0.201 on "
        "full-sample filtered labels at the 240-month window (0.207 / 0.159 at 120). "
        "Threshold kept by decision, spec §9 Q8 (2026-09-04)."),
}


def share(labels: pd.Series, start: str, end: str, regs: list[str]) -> float:
    s = labels[(labels.index >= pd.Timestamp(start)) & (labels.index <= pd.Timestamp(end) + pd.offsets.MonthEnd(0))]
    return float(s.isin(regs).mean()) if len(s) else float("nan")


def history_metrics(labels: pd.Series, quad_theta: pd.Series, probs: pd.DataFrame) -> dict:
    nb = nber_flag(labels.index)
    low = ["Contraction", "Stagflation"]
    return {
        "gfc_contraction_hmm": share(labels, "2008-09", "2009-06", ["Contraction"]),
        "gfc_contraction_quadrants": share(quad_theta, "2008-09", "2009-06", ["Contraction"]),
        "covid_contraction_hmm": share(labels, "2020-03", "2020-06", ["Contraction"]),
        "inflation_2021_22_high_hmm": share(labels, "2021-06", "2022-12", ["Overheating", "Stagflation"]),
        "nber_low_growth_hmm": float(labels[nb].isin(low).mean()),
        "non_nber_contraction_hmm": float(labels[~nb].eq("Contraction").mean()),
        "share_max_prob_gt_095": float((probs.max(axis=1) > 0.95).mean()),
    }


def model_metrics(res) -> dict:
    hmm = res.hmm
    q0 = res.quadrant0.reindex(hmm.emission_labels.index)
    nz = (res.G.reindex(q0.index) != 0) & (res.P.reindex(q0.index) != 0)
    target = symmetric_means(res.G, res.P, res.est_mask)
    # trend-step exactness on the factor actually used
    from .pipeline import trend_kwargs
    kw = trend_kwargs(res.params)
    full = make_gap(res.growth_factor["factor"], res.params["method"], res.est_mask, **kw)
    cut_idx = res.growth_factor.index[res.growth_factor.index <= pd.Timestamp("2015-12-31")]
    cut = make_gap(res.growth_factor["factor"].loc[cut_idx], res.params["method"], res.est_mask.loc[cut_idx], **kw)
    d = (full.loc[cut.index, "gap"] - cut["gap"]).abs().dropna()
    return {
        "emission_only_agreement": float((hmm.emission_labels[nz] == q0[nz]).mean()),
        "means_unmoved_maxabs": float(np.abs(hmm.means - target).max()),
        "min_transition_prob": float(hmm.transmat.to_numpy().min()),
        "trend_step_realtime_maxabs": float(d.max()),
        "filtered_vs_smoothed_agreement": float((hmm.labels_filtered == hmm.labels_smoothed_expost).mean()),
    }


def truncation_metrics(path: str, cutoffs=("2015-12-31", "2007-12-31"), **kw) -> dict:
    from .pipeline import run_pipeline
    full = run_pipeline(path, **kw)
    out = {}
    for cut in cutoffs:
        part = run_pipeline(path, asof=cut, **kw)
        idx = part.hmm.labels_filtered.index
        year = cut[:4]
        out[f"trunc_{year}_agreement_hmm"] = float((full.hmm.labels_filtered.reindex(idx) == part.hmm.labels_filtered).mean())
        out[f"trunc_{year}_agreement_quad"] = float((full.quadrant.reindex(idx) == part.quadrant).mean())
    return out


def seed_metric(path: str, seeds=(0, 1, 2), **kw) -> float:
    from .pipeline import run_pipeline
    runs = [run_pipeline(path, seed=s, **kw).hmm.labels_filtered for s in seeds]
    return float(sum((runs[0] != r).sum() for r in runs[1:]))


_OPS = {">=": lambda v, t: v >= t, "<=": lambda v, t: v <= t}


def evaluate(values: dict) -> pd.DataFrame:
    rows = []
    for t in THRESHOLDS:
        v = values.get(t["name"], np.nan)
        is_nan = v is None or (isinstance(v, float) and np.isnan(v))
        ok = bool(_OPS[t["op"]](v, t["value"])) if not is_nan else False
        known_failure = (t["name"] in KNOWN_FAILURES) and not is_nan
        rows.append(dict(name=t["name"], value=v, op=t["op"], threshold=t["value"], passed=ok, rationale=t["rationale"],
                         known_failure=known_failure))
    for n in REPORT_ONLY:
        rows.append(dict(name=n, value=values.get(n, np.nan), op="report", threshold=np.nan, passed=True,
                         rationale=REPORT_RATIONALE.get(n, REPORT_DEFAULT_RATIONALE), known_failure=False))
    return pd.DataFrame(rows).set_index("name")


def blocking_failures(table: pd.DataFrame) -> list[str]:
    """Names of failed tests that are not declared in KNOWN_FAILURES."""
    bad = table[~table["passed"] & ~table["known_failure"]]
    return bad.index.tolist()


def all_passed(table: pd.DataFrame) -> bool:
    """True when every threshold passes or is a declared known failure."""
    return len(table) > 0 and not blocking_failures(table)
