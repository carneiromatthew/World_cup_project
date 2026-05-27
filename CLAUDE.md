# World Cup 2026 Prediction Project

DataCamp competition: predict all 104 FIFA World Cup 2026 matches.
**Submission deadline: 2026-06-10 09:00 UTC** (notebook must be published on DataCamp before then).

## Files

```
notebook.ipynb                      # The submission file — must keep this exact name
data/group_fixtures.csv             # 72 group-stage matches (read-only)
data/knockout_slots.csv             # 32 knockout slots with bracket linkage (read-only)
data/international_results.csv      # Kaggle martj42 — download manually, see Section 3b
```

Download `international_results.csv` from:
https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017
Extract `results.csv`, rename to `international_results.csv`, place in `data/`.

## Competition scoring

| Field | Points |
|---|---|
| Exact scoreline | 25 |
| Correct GD or correct total goals | 10 |
| Corners exact | 10 |
| Corners off by 2 | 5 |
| Yellow cards exact | 10 |
| Yellow cards off by 1 | 5 |
| Red cards exact | 5 |
| Group `winning_team` correct | 40 |
| KO matchup both teams correct | 20 |
| KO matchup one team correct | 10 |
| KO `match_winner` correct | 20 |
| KO `penalties` correct | 5 |

Multipliers: Group ×1 · R32 ×1 · R16 ×2 · QF ×4 · SF ×8 · 3rd-place ×8 · Final ×16

**Highest-leverage fields (in order):** `winning_team` (40 pts × 72 matches), knockout team names (multiplied), `match_winner` in late rounds, then scorelines.

## Required output schema

`group_predictions` (72 rows) — fills `predicted_home_goals` (int), `predicted_away_goals` (int), `corners` (int), `yellow_cards` (int), `red_cards` (int), `winning_team` (str: "home"/"away"/"draw")

`knockout_predictions` (32 rows) — fills `predicted_home_team` (str), `predicted_away_team` (str), `predicted_home_goals` (int), `predicted_away_goals` (int), `corners` (int), `yellow_cards` (int), `red_cards` (int), `match_winner` (str: "home"/"away"), `penalties` (bool: True/False)

Critical: `winning_team` must be consistent with the predicted score. `match_winner` can only be "home" or "away" (no draws). `penalties` must be a Python bool, not a string.

## Current implementation (Poisson GLM — complete)

The notebook runs end-to-end and passes all validation checks. Pipeline:

1. **Elo ratings** — hardcoded for all 48 teams (fallback for teams with sparse match history)
2. **Poisson GLM** — Sections 3b–3e fit a Maher-style model on historical international results:
   - Source: `data/international_results.csv` (Kaggle martj42, all matches 2015–2025 involving ≥1 WC team; friendlies weight=0.3)
   - Model: `log(λ) = intercept + attack_team + defense_opponent + β_home × home`, fitted with `freq_weights` (1.0 competitive, 0.3 friendlies)
   - Goals capped at 5 per team in training data (reduces leverage of blowouts; Dixon-Coles 1997)
   - All WC matches are neutral → home flag = 0 for all predictions
   - Teams with fewer than 10 appearances in training data fall back to Elo
3. **`get_lambdas(home_team, away_team)`** — central function; picks GLM or Elo per team automatically
4. **Score prediction** — modal cell of the joint Poisson grid (up to 8×8)
5. **Group winners** — derived directly from the modal score (not a separate probability call)
6. **Standings** — points → GD → GF tiebreaker; all 12 groups
7. **Best-3rd allocation** — backtracking bipartite match; handles any combination of 4 non-qualifying groups
8. **Knockout bracket** — walks matches 73–104 in order, resolves teams from slot descriptions, propagates winners
9. **Constants** — corners=10 (group) / 11 (KO late rounds), yellows=4/5, reds=0 everywhere
10. **Penalties** — True when P(draw after 90 min) > 0.28

Predicted Final (Elo path): **Spain 1–2 Argentina**
Predicted Final (GLM path): re-run after downloading `international_results.csv`.

**Graceful fallback:** if `data/international_results.csv` is absent, sections 3b–3e can be skipped and the notebook runs entirely on Elo ratings. `GLM_INTERCEPT = None` / `attack_params = {}` are initialised as safe defaults in the cell immediately after Section 3.

## Notebook structure

| Section | Content |
|---|---|
| 1 | Setup — imports (numpy, pandas, scipy, statsmodels, os) |
| 2 | Load competition data — group_fixtures.csv + knockout_slots.csv |
| 3 | Elo ratings — hardcoded dict for all 48 teams |
| *(after 3)* | GLM defaults cell — initialises `GLM_INTERCEPT=None`, `attack_params={}`, `defense_params={}` |
| 3b | Load historical match data — reads international_results.csv |
| 3c | Prepare training data — name normalisation, WC-team filter, score cap at 5, long format with weights |
| 3d | Fit Poisson GLM — statsmodels, prints pseudo-R² and home advantage |
| 3e | Extract parameters — attack/defense dicts, GLM vs Elo coverage check |
| 4 | Model helpers — `get_lambdas()`, `score_grid()`, `modal_score()`, `outcome_probs()`, `predict_ko_winner()` |
| 5 | Group predictions — modal score per match, winner derived from score |
| 6 | Group standings — points/GD/GF tiebreakers, all 12 groups |
| 7 | Best-3rd allocation — backtracking bipartite match |
| 8 | Knockout bracket — resolves teams, walks matches 73–104 |
| 9 | Knockout predictions — fills all 9 fields |
| 10 | Validation — assertions for row counts, no NaNs, dtypes, score consistency |
| 11 | Final display — both prediction DataFrames |

## Improvement roadmap (in priority order)

### ✅ Done: fit a real goal model
- Poisson GLM fitted with `statsmodels.formula.api.glm(family=Poisson())`
- Team name normalisation (`TEAM_NAME_MAP`) handles dataset spelling differences
- Coverage check in Section 3e shows which WC teams use GLM vs Elo

### Next: Monte Carlo simulation
- Wrap the group + knockout pipeline in a function that **samples** scorelines from the Poisson grid (instead of taking the mode)
- Run N=10,000 tournaments
- Submit the **modal outcome across simulations** (not the single deterministic pass)
- This is the single biggest accuracy win after the goal model

### Polish (if time allows)
- Dixon-Coles low-score correction (one extra parameter `ρ`; improves exact-score hit rate)
- Recent-form adjustment (last-10-match GD per team; weight recent matches more)
- Confederation bonus (~3–5% λ boost for UEFA/CONMEBOL in knockout rounds)

## Key invariants to maintain

- `winning_team` must always equal the outcome implied by the predicted score — derive it from the score, never from a separate `predict_winner()` call
- Knockout scores must never be draws — if the modal score is level, bump the winner's goals by 1
- `penalties` must be `bool` not string or int
- `allocate_best_thirds(best8_groups)` uses backtracking — do not replace with a hardcoded lookup
- Run "Restart Kernel and Run All" before every submission check

## Pitfalls documented during build

- `winning_team` derived from `predict_winner()` (probability-based) can disagree with the modal score — always derive from the score
- The greedy fallback for best-3rd allocation fails for some group combinations — the backtracking algorithm in Section 7 handles all cases
- `Côte d'Ivoire` and `Curaçao` contain non-ASCII; already in `ELO` dict with correct Unicode characters
- Knockout scores are post-extra-time; the penalty shootout result is NOT included in the score
- `data/group_fixtures.csv` uses the column name `date_utc`, not `date`
- `GLM_INTERCEPT`, `attack_params`, `defense_params` must be initialised **before** Section 4 or the notebook crashes when 3b–3e are skipped — the defaults cell after Section 3 handles this
- The martj42 dataset uses different team name spellings; add entries to `TEAM_NAME_MAP` in Section 3c if the coverage check in 3e shows a WC team is missing
- The GLM drops one reference team (alphabetically first); all other teams' parameters are relative to that team — the absolute values are meaningless, only differences matter
