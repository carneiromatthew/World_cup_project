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
data/squad_market_values.csv        # Transfermarkt combined squad value (£m) for all 48 WC teams (Section 3e-mv)
data/fifa_rankings.csv              # FIFA World Ranking points (June 2026) for all 48 WC teams (Section 3e-mv; 37 exact, 11 rank-derived)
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
2b. **Current-strength blend (Section 3e-mv)** — folds a *current* (present-day) team-strength signal into the goal model so predictions aren't purely historical. The external rating is the **average of two z-scored, present-day sources**: squad market value (`data/squad_market_values.csv`, Transfermarkt, z-score of log value) and FIFA World Ranking points (`data/fifa_rankings.csv`, June 2026, z-score of raw points). `get_lambdas` blends the GLM/Elo log-λ toward the rating-implied log-λ: `log λ = (1-w)·log λ_GLM + w·[log(base) + γ·(rating_att − rating_def)]`, with `w=0.35`, `γ=0.22`. Tuned on a 2024–2025 time-split holdout evaluated on **WC-vs-WC** matches only (the real prediction scenario): GLM-only OOS pseudo-R² 0.067 → blended ~0.082. The two sources correlate ~0.81 (same strength axis) — averaging is a **robustness hedge, not an additive stack** (an empirical test, `scripts/test_fifa_ranking.py`, confirmed stacking both gives no lift over the better one alone; the average just guards against either source being wrong for a given team). All 48 WC teams covered 1:1 (no name map needed). The variable stays named `MV_RATING` for back-compat; each file is optional and the blend uses whatever is present. Graceful fallback: `MV_BLEND_W=0` disables the blend if both files are absent.
3. **`get_lambdas(home_team, away_team)`** — central function; picks GLM or Elo per team automatically, then applies the market-value blend (2b)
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
Predicted Final (GLM + Monte Carlo + current-strength blend): **Brazil 2–1 Argentina** (most likely final Brazil 21% vs Argentina 16%; champion probs: Brazil 17.8%, Spain 13.7%, Argentina 12.5%, England 10.0%, France 8.2%, Portugal 7.4%). The blend spreads the title race toward high-strength sides vs the pre-blend Brazil 25% / Argentina 13% / Spain 13%; adding the FIFA-ranking source (Argentina #1, Spain #2 in June 2026) lifts Argentina/Spain slightly vs market-value-only.

**Graceful fallback:** if `data/international_results.csv` is absent, sections 3b–3e can be skipped and the notebook runs entirely on Elo ratings. `GLM_INTERCEPT = None` / `attack_params = {}` are initialised as safe defaults in the cell immediately after Section 3. The same defaults cell initialises `STAT_CORNERS` / `STAT_YELLOW` / `STAT_RED` to the old hardcoded constants, so if `data/International_match_stats_consolidated.csv` is absent (Section 3f skipped) the corners/cards predictions revert to the original behaviour. Stub functions `predict_match_corners` / `predict_match_yellow` are also defined in the defaults cell, returning the bucket constant, so Sections 5 and 8 never crash even if 3f is skipped. The defaults cell also sets `MV_RATING={}` / `MV_BLEND_W=0.0` / `MV_GAMMA` / `MV_BASE`, so if **both** strength files (`data/squad_market_values.csv`, `data/fifa_rankings.csv`) are absent (Section 3e-mv skipped) `get_lambdas` runs the unblended GLM/Elo path unchanged. If only one of the two is present, 3e-mv blends on that one alone.

## Notebook structure

| Section | Content |
|---|---|
| 1 | Setup — imports (numpy, pandas, scipy, statsmodels, os) |
| 2 | Load competition data — group_fixtures.csv + knockout_slots.csv |
| 3 | Elo ratings — hardcoded dict for all 48 teams |
| *(after 3)* | Defaults cell — initialises `GLM_INTERCEPT=None`, `attack_params={}`, `defense_params={}`, `STAT_CORNERS`/`STAT_YELLOW`/`STAT_RED` (3f fallbacks), and `MV_RATING={}`/`MV_BLEND_W=0`/`MV_GAMMA`/`MV_BASE` (3e-mv fallbacks) |
| 3b | Load historical match data — reads international_results.csv |
| 3c | Prepare training data — name normalisation, WC-team filter, score cap at 5, long format with weights |
| 3d | Fit Poisson GLM — statsmodels, prints **in-sample** pseudo-R² with the "club-league benchmark is misleading" caveat |
| 3d-cv | **Honest out-of-sample check** — refits on a 2015–2023 / 2024–2025 time split, reports OOS pseudo-R² (~0.21) and the overfit gap; leaves production `glm_model` untouched |
| 3e | Extract parameters — attack/defense dicts, GLM vs Elo coverage check |
| 3e-mv | **Current-strength blend** — loads squad_market_values.csv + fifa_rankings.csv, z-scores and averages them into `MV_RATING`, sets `MV_BLEND_W=0.35`/`MV_GAMMA=0.22` |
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
- Predicted Final (pre-blend GLM path): **Brazil 2–1 Argentina**; champion probs: Brazil 25%, Argentina/Spain 13% — *superseded by the current-strength blend (see above), now Brazil 17.8% / Spain 13.7% / Argentina 12.5%*

### ✅ Done: data-driven corners / cards (Section 3f)
- Replaced the hardcoded corners/yellow/red constants with EV-optimal integers derived at runtime from `data/International_match_stats_consolidated.csv` (333 men's senior-tournament matches)
- Per stage bucket (group / ko_early / ko_late), picks the integer maximising expected competition points under the partial-credit scoring; buckets with n<15 borrow the pooled-knockout estimate
- **Per-team model (added):** 40/48 WC teams have direct stats data. `predict_match_corners` / `predict_match_yellow` combine per-team own-rate with bucket scaling and Poisson EV-optimal rounding. Shrinkage k=6 stabilises sparse teams. Two name maps added: `Cabo Verde → Cape Verde Islands`, `USA → United States`.
- **8 teams still missing** from the stats file (Bosnia, Norway, Haiti, Curaçao, Iraq, Jordan, Uzbekistan, New Zealand): these use confederation-average fallback. StatsBomb open data and Kaggle/worldfootballR were checked — no free source covers the missing tournaments (UEFA Nations League, AFC Asian Cup, CONCACAF Gold Cup, OFC Nations Cup).
- The file's match scores are NOT merged into the goal GLM (already covered by martj42)
- Graceful fallback to the old constants if the file is absent; stub functions in defaults cell ensure Sections 5/8 never crash

### ✅ Done: current-strength blend — squad value + FIFA ranking (Section 3e-mv)
- Adds a *current* (present-day) strength signal so predictions aren't purely historical. External rating = **average of two z-scored sources**: `data/squad_market_values.csv` (Transfermarkt combined squad value, £m) and `data/fifa_rankings.csv` (FIFA World Ranking points, June 2026). Both map 1:1 to the fixture names (no name map needed).
- Folded into `get_lambdas` as a log-λ blend (`w=0.35`, `γ=0.22`); see implementation note 2b. Tuned + validated on the same 2024–2025 time split as 3d-cv, scored on WC-vs-WC matches: OOS pseudo-R² 0.067 → ~0.082.
- **FIFA ranking was tested before adding (`scripts/test_fifa_ranking.py`):** as a *single* blend signal FIFA (0.085) edged market value (0.080), but the two correlate ~0.81 and a combined stack gave **no lift over the better one alone** — they are the same strength axis, not complementary. So FIFA is added as a **robustness average**, not an additive term. Caveat noted: the June-2026 FIFA snapshot mildly leaks 2024–2025 results into the holdout, so its solo edge is somewhat inflated — averaging hedges this.
- **Football Manager was considered and rejected:** no free, current (FM26) CSV with real CA/PA exists — public Kaggle FM dumps stop at FM23 and lack CA/PA; FM26 data needs the game + an in-game export plugin, and has no actual squad-list mapping. Market value + FIFA ranking were the practical, strongly-predictive alternatives.
- Graceful fallback: `MV_BLEND_W=0` (set in defaults cell) disables the blend if both files are absent; if only one is present it blends on that one.

### ✅ Done: addressed the "R² too high" / overfitting concern (Section 3d-cv)
- The in-sample McFadden pseudo-R² (0.285) only *looks* alarming against the 0.03–0.08 club-league benchmark. International football spans Argentina→Curaçao, so it legitimately explains more goal variance.
- Added a time-split cross-validation cell (3d-cv) that reports the honest **out-of-sample** pseudo-R² (~0.21) and the overfit gap (~0.08). The 3d print now carries the "club-league benchmark is misleading" caveat.
- **Regularization was tested and deliberately NOT applied:** an L2 sweep showed the optimal penalty is ≈0; forcing R² down into the "textbook" range collapses OOS accuracy by ~⅔. The diagnostic lives in `scripts/diagnose_overfit.py`. Do **not** add ridge to make the printed number smaller — it makes predictions worse.

### Polish (if time allows)
- Dixon-Coles low-score correction (one extra parameter `ρ`; improves exact-score hit rate)
- Recent-form adjustment (last-10-match GD per team; weight recent matches more)
- Confederation bonus (~3–5% λ boost for UEFA/CONMEBOL in knockout rounds)

## Key invariants to maintain

- `winning_team` must always equal the outcome implied by the predicted score — derive it from the score, never from a separate `predict_winner()` call
- Knockout scores must never be draws — if the modal score is level, bump the winner's goals by 1
- `penalties` must be `bool` not string or int
- `allocate_best_thirds(best8_groups)` uses backtracking — do not replace with a hardcoded lookup
- KO slot teams come from the Monte Carlo **marginal mode** per slot (Section 7b), not deterministic winner-propagation — keep `predict_ko_match` deriving the score for the chosen pairing so score/winner stay consistent
- `MV_RATING`/`MV_BLEND_W`/`MV_GAMMA`/`MV_BASE` must be initialised in the defaults cell **before** Section 4 — `get_lambdas` reads them on every call; `MV_BLEND_W=0` is the safe no-op default
- Do NOT raise regularization to lower the printed pseudo-R² — verified to hurt out-of-sample accuracy (see `scripts/diagnose_overfit.py`). The honest fix is the 3d-cv OOS report, not shrinking the number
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
