# NBA Game Outcome Prediction

A clean quantitative research project for predicting NBA game outcomes with machine learning. The objective is to estimate whether the home team wins a completed NBA game using only information that would have been available before tipoff.

This is not a betting system. It does not ingest odds, estimate edge, optimize stake sizing, or evaluate profit.

## Project Scope

- Predict binary game outcomes: `home_win`.
- Use chronological validation instead of random splitting.
- Build features from prior team performance only.
- Compare simple baselines against Logistic Regression and XGBoost.
- Report Accuracy, ROC-AUC, Log Loss, and Brier Score.

## Repository Structure

```text
.
├── data/
│   ├── raw/                  # Place full historical CSVs here
│   └── sample/games.csv      # Small reproducible smoke-test dataset
├── notebooks/
│   ├── 01_data_audit.ipynb
│   └── 02_model_evaluation.ipynb
├── scripts/
│   ├── import_reference_dataset.py
│   ├── run_prepared_pipeline.py
│   ├── run_pipeline.py
│   └── predict.py
├── src/nba_prediction/
│   ├── data.py               # Raw CSV validation and loading
│   ├── features.py           # Leakage-safe prior-game features
│   ├── split.py              # Time-based train/test split
│   ├── models.py             # Baselines, Logistic Regression, XGBoost
│   ├── comparison.py         # Strategy/model comparison tables
│   ├── predict.py            # Saved-model prediction helper
│   ├── evaluation.py         # Classification metrics
│   ├── pipeline.py           # End-to-end orchestration
│   └── run_pipeline.py       # CLI entry point
├── models/                   # Fitted model artifacts
└── tests/
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-build-isolation
```

## Run the Pipeline

Smoke test with the included sample data:

```bash
nba-prediction \
  --data data/sample/games.csv \
  --output-dir artifacts \
  --model-dir models \
  --rolling-window 3 \
  --test-size 0.3
```

For local source imports without installing the package, run with:

```bash
PYTHONPATH=src python3 -m nba_prediction.run_pipeline --data data/sample/games.csv
```

Outputs:

- `artifacts/metrics.json`
- `artifacts/run_metadata.json`
- `artifacts/predictions.csv`
- `artifacts/modeling_frame.csv`
- `artifacts/strategy_comparison.csv`
- `artifacts/comparison_summary.md`
- fitted model files in `models/`

## Raw Data Contract

The pipeline expects one row per completed game.

Required columns:

| Column | Description |
| --- | --- |
| `game_id` | Stable unique game identifier |
| `game_date` | Game date, parseable as a date |
| `season` | Season label or starting year |
| `home_team` | Home team abbreviation |
| `away_team` | Away team abbreviation |
| `home_score` | Final home score |
| `away_score` | Final away score |

Optional home/away box-score stat pairs are used automatically when present:

- `home_field_goal_pct`, `away_field_goal_pct`
- `home_three_point_pct`, `away_three_point_pct`
- `home_free_throw_pct`, `away_free_throw_pct`
- `home_rebounds`, `away_rebounds`
- `home_assists`, `away_assists`
- `home_turnovers`, `away_turnovers`

## Leakage Controls

The feature pipeline converts each game into team-game history, sorts by `team`, `game_date`, and `game_id`, then shifts every performance series by one game before computing rolling and expanding means. This means a model row for a game can use a team's earlier games, but never that game's score, win/loss, or box-score values.

The final train/test split is chronological. Future games are reserved as the holdout set.

## Features

The project supports two feature paths.

The raw-game pipeline starts from one row per completed game and builds leakage-safe prior-game features:

- Prior scoring: `points_for`, `points_against`, `point_diff`
- Prior win rate: `win`
- Rest/context: `days_rest`, `games_played_before`
- Rolling means over recent games, for example `prior_points_for_mean_5`
- Season-to-date expanding means, for example `prior_win_season_mean`
- Home/away versions of every prior stat
- Matchup differences, for example `diff_prior_point_diff_mean_5`

When available in raw data, the raw-game pipeline also uses prior rolling and season-to-date versions of:

- Field goal percentage
- Three-point percentage
- Free throw percentage
- Rebounds
- Assists
- Turnovers

The prepared reference pipeline uses pregame team-strength features from the reference SQLite dataset after conversion:

- Wins, losses, games played, and win percentage
- Shooting volume and efficiency: FGM, FGA, FG%, 3PM, 3PA, 3P%, FTM, FTA, FT%
- Rebounding: offensive, defensive, total rebounds
- Playmaking and ball control: assists, turnovers
- Defensive box-score stats: steals, blocks, blocks against
- Fouls and fouls drawn
- Points and plus-minus
- NBA rank fields for the same team statistics
- Home-team value, away-team value, and `home - away` difference for paired features
- Home rest days, away rest days, and rest-day difference

The prepared pipeline excludes `OU`, `OU-Cover`, and `Score` because those are betting or post-game fields.

## Planned Features

Likely next additions:

- Separate last 5, last 10, and last 20 game windows
- Back-to-back, three-in-four, and travel-distance indicators
- Elo or Glicko-style team strength ratings
- Strength-of-schedule adjusted recent form
- Offensive rating, defensive rating, pace, and net rating
- Injuries and expected player availability
- Starting lineup continuity and minutes continuity
- Home-court distance/travel fatigue
- Rest advantage after overtime games
- Walk-forward validation by season instead of one final holdout split
- Calibration diagnostics such as reliability curves and expected calibration error

## Models

- `majority_baseline`: predicts the training-set class prior.
- `home_team_baseline`: always predicts home win.
- `logistic_regression`: median imputation, standardization, Logistic Regression.
- `xgboost`: median imputation, shallow regularized XGBoost classifier.

## Evaluation

The pipeline reports:

- Accuracy
- ROC-AUC
- Log Loss
- Brier Score

Log Loss and Brier Score are especially useful because this is a probabilistic prediction problem, not just a label classification task.

## Strategy Comparison

The project also creates a simple outcome-selection comparison:

- `bet_home_team`: always choose the home team.
- `bet_actual_winning_team_oracle`: always choose the actual winner after the game is known.
- `model_*`: choose the home team when a model predicts `P(home_win) >= 0.50`.

The word `bet` here means "select this team as the predicted winner" for comparison with common sports language. It does not mean a wagering system. The oracle row is not deployable; it is included only as a sanity-check upper bound.

The main written conclusion is saved to:

```bash
artifacts/comparison_summary.md
```

The included `data/sample/games.csv` is only a smoke-test fixture. It is intentionally small, so any high score from that file, including perfect accuracy, is not evidence of real NBA predictive power. Use a multi-season historical dataset before drawing a portfolio-level modeling conclusion.

## Reference Dataset

The reference repository data can be stored locally under:

```text
data/raw/reference/
├── dataset.sqlite
├── TeamData.sqlite
├── nba-2023-UTC.csv
├── nba-2024-UTC.csv
└── nba-2025-UTC.csv
```

The schedule CSV files are not enough for full model training because many `Result` values are blank. The most useful file is `dataset.sqlite`, especially table `dataset_2012-26`, which contains 16,969 prepared game-level rows from 2012-11-04 through 2026-01-07.

Convert that SQLite table into this project's prepared schema:

```bash
python scripts/import_reference_dataset.py \
  --sqlite data/raw/reference/dataset.sqlite \
  --table dataset_2012-26 \
  --output data/processed/reference_dataset_2012_26.csv
```

The converter excludes betting/post-game columns:

- `OU`
- `OU-Cover`
- `Score`

Run models on the converted prepared dataset:

```bash
python scripts/run_prepared_pipeline.py \
  --data data/processed/reference_dataset_2012_26.csv \
  --output-dir artifacts/reference \
  --model-dir models/reference \
  --test-size 0.2
```

Latest local reference run:

| Strategy | Accuracy | ROC-AUC | Log Loss | Brier Score |
| --- | ---: | ---: | ---: | ---: |
| Higher pregame win percentage, home on tie | 0.680 | 0.680 | 11.533 | 0.320 |
| XGBoost | 0.671 | 0.732 | 0.607 | 0.209 |
| Logistic Regression | 0.666 | 0.728 | 0.606 | 0.209 |
| Majority baseline | 0.547 | 0.500 | 0.691 | 0.249 |
| Always home team | 0.547 | 0.500 | 16.323 | 0.453 |
| Actual winner oracle | 1.000 | 1.000 | 0.000 | 0.000 |

The oracle row is not deployable because it uses the true winner after the game. It is included only as an upper-bound sanity check.

The higher-win-percentage rule has the best hard-pick accuracy in this run, but its probability metrics are poor because it makes 0/1 predictions. The ML models are better probabilistic forecasters: they have higher ROC-AUC and much better log loss/Brier score.

## Prediction

After training, generate probabilities from a saved model:

```bash
nba-predict \
  --data data/sample/games.csv \
  --model models/logistic_regression.joblib \
  --output artifacts/logistic_regression_predictions.csv \
  --rolling-window 3
```

## Tests

```bash
pytest
```

The tests verify basic schema loading, leakage-safe shifted features, and end-to-end pipeline execution.

## Troubleshooting

On macOS, XGBoost may require an OpenMP runtime. If `xgboost` raises an error about `libomp.dylib`, install it with your system package manager, for example:

```bash
brew install libomp
```

## Reference Project

This project was oriented by the public structure of [kyleskom/NBA-Machine-Learning-Sports-Betting](https://github.com/kyleskom/NBA-Machine-Learning-Sports-Betting), but it intentionally narrows the scope to statistical game outcome prediction. Betting, odds, expected value, and bankroll logic are excluded.
