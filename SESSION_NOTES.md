# Session notes

Newest first. The project's running status lives in `status.md`; these are per-session notes.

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
