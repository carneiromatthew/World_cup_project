# World Cup 2026 Prediction Project

DataCamp competition: predict all 104 FIFA World Cup 2026 matches.
**Submission deadline: 2026-06-10 09:00 UTC** (notebook must be published on DataCamp before then).

## Files

```
notebook.ipynb                      # The submission file — must keep this exact name
data/group_fixtures.csv             # 72 group-stage matches (read-only)
data/knockout_slots.csv             # 32 knockout slots with bracket linkage (read-only)
data/international_results.csv      # Kaggle martj42 — download manually, see Section 3b
data/International_match_stats_consolidated.csv  # 333 men's tournament matches w/ corners + cards (Section 3f)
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
7b. **Monte Carlo simulation** — samples N=10,000 full tournaments; the modal team per KO slot drives advancement (Design A hybrid)
8. **Knockout bracket** — KO slot teams come from the simulation; scoreline is the analytic modal score of the predicted pairing
9. **Corners / cards (Section 3f)** — EV-optimal integers derived at runtime from `data/International_match_stats_consolidated.csv` (333 men's senior-tournament matches), segmented by stage bucket (group / ko_early = R32+R16 / ko_late = QF+SF+3rd+Final). For each bucket the prediction is the single integer that maximises expected competition points under the partial-credit rules. Derived values: group {corners 7, yellow 3, red 0}, ko_early {9, 2, 0}, ko_late {9, 3, 0}. Falls back to the old constants (corners 10/11, yellow 4/5, red 0) if the file is absent.
   - **Per-team model (added):** 40/48 WC teams have direct stats; the other 8 use confederation-average fallback. Each match prediction is `predict_match_corners(home, away, bucket)` / `predict_match_yellow(home, away, bucket)` — per-team rates (own corners/yellow per match) scaled by the stage-bucket baseline, with Poisson EV-optimal rounding. Shrinkage (k=6 pseudo-matches at global mean) prevents sparse teams from dominating. Name maps: `Cabo Verde → Cape Verde Islands`, `USA → United States`.
   - **Confederation fallbacks for 8 missing teams:** Bosnia & Herzegovina / Norway → UEFA mean; Haiti / Curaçao → CONCACAF mean; Iraq / Jordan / Uzbekistan → AFC mean; New Zealand → global mean.
10. **Penalties** — True when pairing's P(draw after 90 min) exceeds the 72.5th-pct threshold (~28% of KO matches)

Predicted Final (Elo path): **Spain 1–2 Argentina**
Predicted Final (GLM + Monte Carlo): **Brazil 2–1 Argentina** (champion probs: Brazil 25%, Argentina 13%, Spain 13%).

**Graceful fallback:** if `data/international_results.csv` is absent, sections 3b–3e can be skipped and the notebook runs entirely on Elo ratings. `GLM_INTERCEPT = None` / `attack_params = {}` are initialised as safe defaults in the cell immediately after Section 3. The same defaults cell initialises `STAT_CORNERS` / `STAT_YELLOW` / `STAT_RED` to the old hardcoded constants, so if `data/International_match_stats_consolidated.csv` is absent (Section 3f skipped) the corners/cards predictions revert to the original behaviour. Stub functions `predict_match_corners` / `predict_match_yellow` are also defined in the defaults cell, returning the bucket constant, so Sections 5 and 8 never crash even if 3f is skipped.

## Notebook structure

| Section | Content |
|---|---|
| 1 | Setup — imports (numpy, pandas, scipy, statsmodels, os) |
| 2 | Load competition data — group_fixtures.csv + knockout_slots.csv |
| 3 | Elo ratings — hardcoded dict for all 48 teams |
| *(after 3)* | Defaults cell — initialises `GLM_INTERCEPT=None`, `attack_params={}`, `defense_params={}`, and `STAT_CORNERS`/`STAT_YELLOW`/`STAT_RED` (fallback constants for Section 3f) |
| 3b | Load historical match data — reads international_results.csv |
| 3c | Prepare training data — name normalisation, WC-team filter, score cap at 5, long format with weights |
| 3d | Fit Poisson GLM — statsmodels, prints pseudo-R² and home advantage |
| 3e | Extract parameters — attack/defense dicts, GLM vs Elo coverage check |
| 3f | Match-stats model — EV-optimal corners/yellow/red per stage bucket from International_match_stats_consolidated.csv |
| 4 | Model helpers — `get_lambdas()`, `score_grid()`, `modal_score()`, `outcome_probs()`, `predict_ko_winner()` |
| 5 | Group predictions — modal score per match, winner derived from score |
| 6 | Group standings — points/GD/GF tiebreakers, all 12 groups |
| 7 | Best-3rd allocation — backtracking bipartite match |
| 7b | Monte Carlo simulation — samples N=10,000 tournaments; modal team per KO slot |
| 8 | Knockout bracket — KO slot teams from sim (7b), scoreline analytic per pairing |
| 9 | Knockout predictions — fills all 9 fields |
| 10 | Validation — assertions for row counts, no NaNs, dtypes, score consistency |
| 11 | Final display — both prediction DataFrames |

## Improvement roadmap (in priority order)

### ✅ Done: fit a real goal model
- Poisson GLM fitted with `statsmodels.formula.api.glm(family=Poisson())`
- Team name normalisation (`TEAM_NAME_MAP`) handles dataset spelling differences
- Coverage check in Section 3e shows which WC teams use GLM vs Elo

### ✅ Done: Monte Carlo simulation (Section 7b)
- `_simulate(rng)` samples one full tournament: every group + knockout match drawn from its Poisson grid via `rng.poisson(λ)`; draws in KO resolved by `P(home wins | decided)`
- Runs N=10,000 sims (seed=42, reproducible); `Counter`s tally home/away/winner team per KO `match_id`
- **Design A (hybrid):** KO slot teams = modal team across sims (`ko_modal_home`/`ko_modal_away`); scorelines stay analytic (`predict_ko_match` → modal cell of that pairing). Group-stage predictions unchanged (per-match modal).
- ~3s for 10k sims thanks to lambda/win-split caching (`_cached_lam`, `_cached_winsplit`)
- Predicted Final (GLM path): **Brazil 2–1 Argentina**; champion probs: Brazil 25%, Argentina/Spain 13%

### ✅ Done: data-driven corners / cards (Section 3f)
- Replaced the hardcoded corners/yellow/red constants with EV-optimal integers derived at runtime from `data/International_match_stats_consolidated.csv` (333 men's senior-tournament matches)
- Per stage bucket (group / ko_early / ko_late), picks the integer maximising expected competition points under the partial-credit scoring; buckets with n<15 borrow the pooled-knockout estimate
- **Per-team model (added):** 40/48 WC teams have direct stats data. `predict_match_corners` / `predict_match_yellow` combine per-team own-rate with bucket scaling and Poisson EV-optimal rounding. Shrinkage k=6 stabilises sparse teams. Two name maps added: `Cabo Verde → Cape Verde Islands`, `USA → United States`.
- **8 teams still missing** from the stats file (Bosnia, Norway, Haiti, Curaçao, Iraq, Jordan, Uzbekistan, New Zealand): these use confederation-average fallback. StatsBomb open data and Kaggle/worldfootballR were checked — no free source covers the missing tournaments (UEFA Nations League, AFC Asian Cup, CONCACAF Gold Cup, OFC Nations Cup).
- The file's match scores are NOT merged into the goal GLM (already covered by martj42)
- Graceful fallback to the old constants if the file is absent; stub functions in defaults cell ensure Sections 5/8 never crash

### Polish (if time allows)
- Pseudo-R² (McFadden) is higher than the normal threshold- there is overfitting curently in this model
- Dixon-Coles low-score correction (one extra parameter `ρ`; improves exact-score hit rate)
- Recent-form adjustment (last-10-match GD per team; weight recent matches more)
- Confederation bonus (~3–5% λ boost for UEFA/CONMEBOL in knockout rounds)

## Key invariants to maintain

- `winning_team` must always equal the outcome implied by the predicted score — derive it from the score, never from a separate `predict_winner()` call
- Knockout scores must never be draws — if the modal score is level, bump the winner's goals by 1
- `penalties` must be `bool` not string or int
- `allocate_best_thirds(best8_groups)` uses backtracking — do not replace with a hardcoded lookup
- KO slot teams come from the Monte Carlo **marginal mode** per slot (Section 7b), not deterministic winner-propagation — keep `predict_ko_match` deriving the score for the chosen pairing so score/winner stay consistent
- Run "Restart Kernel and Run All" before every submission check

## Pitfalls documented during build

- `winning_team` derived from `predict_winner()` (probability-based) can disagree with the modal score — always derive from the score
- The greedy fallback for best-3rd allocation fails for some group combinations — the backtracking algorithm in Section 7 handles all cases
- `Côte d'Ivoire` and `Curaçao` contain non-ASCII; already in `ELO` dict with correct Unicode characters
- Knockout scores are post-extra-time; the penalty shootout result is NOT included in the score
- `data/group_fixtures.csv` uses the column name `date_utc`, not `date`
- `GLM_INTERCEPT`, `attack_params`, `defense_params` must be initialised **before** Section 4 or the notebook crashes when 3b–3e are skipped — the defaults cell after Section 3 handles this
- `STAT_CORNERS`/`STAT_YELLOW`/`STAT_RED` must likewise be initialised in that same defaults cell **before** Sections 5/8 use them, so the notebook still runs if Section 3f is skipped
- `predict_match_corners` / `predict_match_yellow` must also be stubbed in the defaults cell — they're called inside the prediction loops in Sections 5 and 8, so they must exist even when 3f is skipped
- Two stats files exist in `data/`: use `International_match_stats_consolidated.csv` (333 men's senior matches), NOT `statsbomb_international_match_stats.csv` (512 rows — includes women's + U20, which would bias corners/cards)
- The martj42 dataset uses different team name spellings; add entries to `TEAM_NAME_MAP` in Section 3c if the coverage check in 3e shows a WC team is missing
- The GLM drops one reference team (alphabetically first); all other teams' parameters are relative to that team — the absolute values are meaningless, only differences matter
- Marginal-mode KO submission can place the **same team in two slots** (e.g. modal winner *and* modal runner-up of the same group, or a finalist also appearing as modal 3rd-place team). This is expected: each slot is scored independently, so the per-slot argmax maximises EV even when the resulting bracket is not internally consistent. Do NOT force distinct teams — it lowers per-slot expected points.
