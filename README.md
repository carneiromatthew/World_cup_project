# FIFA World Cup 2026 — Match Prediction Model

A statistical model that predicts **all 104 matches** of the 2026 FIFA World Cup —
scorelines, group winners, the full knockout bracket, and per-match corners and
cards — built as an entry for a **[DataCamp](https://www.datacamp.com/) prediction
competition**.

The competition asks entrants to forecast every fixture of the expanded 48-team
tournament before a ball is kicked, and scores submissions on a partial-credit
basis (exact scorelines, goal difference, group winners, knockout matchups and
winners, plus secondary stats like corners and yellow/red cards). This repository
contains the full modelling pipeline behind one such submission.

> **Predicted champion:** Brazil (17.8%), ahead of Spain (13.7%) and Argentina (12.5%).
> **Predicted final:** Brazil 2–1 Argentina.

---

## How it works

The whole pipeline lives in [`notebook.ipynb`](notebook.ipynb) and runs end-to-end.
At a high level:

1. **Poisson goal model (Maher-style GLM).** A generalised linear model fitted on
   ~10 years of international results (2015–2025) learns each team's attack and
   defence strength: `log(λ) = intercept + attack_team + defence_opponent`. Goals
   are capped at 5 per side (Dixon–Coles) and friendlies are down-weighted.
2. **Current-strength blend.** Because match history is backward-looking, the goal
   rates are blended toward a *present-day* strength rating — the average of
   z-scored **squad market value** (Transfermarkt) and **FIFA World Ranking
   points**. This injects current squad quality that recent results don't yet
   reflect, and was tuned/validated on a 2024–2025 time-split holdout.
3. **Elo fallback.** Teams with sparse match history fall back to a hardcoded Elo
   rating, so every one of the 48 teams is always predictable.
4. **Monte Carlo simulation.** 10,000 full tournaments are sampled from the fitted
   model (group stage → best-third allocation → knockout bracket). The most
   frequent team in each knockout slot drives the submitted bracket, while
   scorelines stay analytic (the most likely score for each predicted pairing).
5. **Corners & cards.** Expected-value-optimal integer predictions derived from a
   dataset of 333 men's senior-tournament matches, segmented by stage and adjusted
   per team.

Every prediction is internally consistent: a match's `winning_team` is always
derived from its predicted score, knockout matches are never draws, and the whole
notebook is reproducible from a fixed random seed.

---

## Repository structure

```
notebook.ipynb        # The full pipeline and competition submission
CLAUDE.md             # Detailed engineering notes (model design, decisions, pitfalls)
data/                 # Input datasets (see "Data setup" below)
scripts/              # Diagnostics: overfitting check, FIFA-ranking ablation
```

| Data file | Description |
|---|---|
| `data/group_fixtures.csv` | 72 group-stage matches (provided) |
| `data/knockout_slots.csv` | 32 knockout slots with bracket linkage (provided) |
| `data/international_results.csv` | Historical international results — **download manually** (see below) |
| `data/International_match_stats_consolidated.csv` | 333 tournament matches with corners + cards |
| `data/squad_market_values.csv` | Combined squad market value (£m) for all 48 teams |
| `data/fifa_rankings.csv` | FIFA World Ranking points (June 2026) for all 48 teams |

---

## Data setup

One large input file is not checked in and must be downloaded:

1. Get the [International football results dataset](https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017)
   from Kaggle (martj42).
2. Extract `results.csv`, rename it to `international_results.csv`, and place it in
   the `data/` folder.

The notebook degrades gracefully if optional data files are missing — it falls back
to Elo ratings and constant secondary stats — but the full model expects all of the
files above.

---

## Running it

Requires Python with `numpy`, `pandas`, `scipy`, and `statsmodels`.

```bash
pip install numpy pandas scipy statsmodels jupyter
jupyter notebook notebook.ipynb     # then Restart Kernel & Run All
```

The notebook produces two prediction tables — `group_predictions` (72 rows) and
`knockout_predictions` (32 rows) — matching the competition's required output
schema, and runs a validation cell that asserts row counts, dtypes, and score
consistency.

---

## Methodology notes

A few choices worth calling out, with the full reasoning in [`CLAUDE.md`](CLAUDE.md):

- **The "high R²" is mostly real, not overfitting.** The in-sample McFadden
  pseudo-R² (~0.29) looks alarming against the 0.03–0.08 range quoted for club-league
  models, but that benchmark assumes similar-strength teams. International football
  spans Argentina to Curaçao, so it legitimately explains more variance. A
  time-split cross-validation reports the honest out-of-sample figure (~0.21).
  Regularisation was tested and deliberately *not* applied — forcing the number down
  hurts real predictive accuracy.
- **Market value and FIFA ranking are averaged, not stacked.** They correlate ~0.81
  (the same strength axis), so an ablation (`scripts/test_fifa_ranking.py`) confirmed
  that using both adds nothing over the better one alone. They're averaged for
  robustness, not as independent signals.

---

*This project was developed as a personal entry for a DataCamp prediction
competition and is shared for educational purposes.*
