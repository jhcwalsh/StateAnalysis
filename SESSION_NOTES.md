# Session notes

Newest first. The project's running status lives in `status.md`; these are per-session notes.

## 2026-11-02 — Inflation gap on the annual rate

**Done**
- Investigated why 2026-08 read Goldilocks with CPI at 3.35% y/y. The inflation gap was 3-month
  momentum: June CPI −0.42% m/m put the 3m pace near 0.2% annualised, a gap of −1.10.
- Inflation now uses the annual rate, a 12-month mean of the monthly inflation-rate diffusion,
  against its 240-month trailing average. Growth stays at 3 months. New `smooth_inflation=12` in
  `pipeline.DEFAULTS`, and `trend_kwargs(params, block)`. Files: `pipeline.py`, `trend.py`
  (docstring), `tests/test_pipeline.py`, `app.py`, `sitedocs.py`, `docs/site/methodology.md`,
  `docs/SPEC.md` (D4, §8).
- `gfc_contraction_hmm` threshold 0.8 → 0.7, James's choice: Sep–Oct 2008 read Stagflation on
  annual inflation (CPI ~5% y/y). 6 months would have passed at 0.8.

**Why**
- James's definition: inflation is an annual rate vs its 20-year average. On the 2026-09 vintage,
  2026-08 → Overheating (rule: Stagflation), walk-forward switches 74 → 44, 81% label agreement
  with the old labels, PIT Sharpes 0.1–0.25 lower (within the vintage swing). Accepted as the cost.
- Methodology also corrected: the diffusion is the monthly inflation *rate*, not a price level.

**Broken / unsure**
- Not deployed. The live site shows the old Goldilocks run until a deploy and refresh.

**Next**
- `deploy states`, then `VINTAGE=2026-09 ~/apps/states/scripts/refresh_states.sh` on the Mini.
- Also fixed: the "Last run" caption printed its vintage sentence twice when there was no last-check record (`app.py` `_freshness`).

## 2026-10-13 — Figure theme checked live; legend frames back on

**Done**
- Checked the deployed figure theme against the PNGs the live site serves (Chrome tab was hidden,
  so no page screenshots): cream ground on saved figures, transparent inline charts, no white,
  heat map ground-to-accent.
- Fixed what that check found: legends printed straight over the regime strips' bars, because
  the theme had set `legend.frameon: False`. `regime_v2/regime_v2/theme.py` now gives every legend
  a borderless 90% cream frame; `regime_v2/tests/test_theme.py` pins it.
- `status.md`: figure theme marked deployed; next steps updated.

**Why**
- One rcParam fix instead of per-call frames: every legend (engine PNGs and app inline charts)
  had lost its mask, and `figures.py:229` was already doing the same by hand.

**Broken / unsure**
- Engine figures 2, 7 and 12 keep the overlap on the live site until the next engine run; a
  restart only redraws the doc figures.

**Next**
- `deploy states`, then `VINTAGE=2026-09 ~/apps/states/scripts/refresh_states.sh` on the Mini to
  redraw the engine figures now rather than in November.
- Optional: fig 12's x-axis starts in 1957 though its data starts in 1999.
