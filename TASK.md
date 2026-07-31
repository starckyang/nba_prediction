# NBA Game Outcome Prediction Project

## 1. Project Overview

Build a machine learning system to predict NBA game outcomes before tip-off.

The objective is to estimate:

P(Home Team Wins)

using historical NBA team performance, matchup statistics, and contextual features.

This project focuses on:
- statistical modeling
- machine learning
- probability prediction
- reproducible research workflow

This is NOT a betting automation system.

The goal is to demonstrate a complete quantitative modeling pipeline.

---

# 2. Reference Repository

Use the following repository as a reference:

https://github.com/kyleskom/NBA-Machine-Learning-Sports-Betting

The repository provides examples of:

- NBA data collection
- feature engineering
- matchup construction
- machine learning models
- prediction workflow

However:

Do NOT directly copy the repository structure.

Create a cleaner research-oriented implementation suitable for a portfolio project.

---

# 3. Core Research Question

Can historical NBA team information provide predictive power for future game outcomes?

Specifically:

Can the model outperform simple baselines when predicting:

Home Win vs Away Win

using only information available before the game?

---

# 4. Prediction Objective

Target variable:

home_win
1 = Home team wins
0 = Away team wins

Model output:

Probability:

P(Home Team Wins)

Example:

Los Angeles Lakers vs Boston Celtics
Predicted Home Win Probability:
63%

---

# 5. Data Requirements

The system should support:

- historical NBA games
- team statistics
- game results
- recent team performance

Possible data sources:

- nba_api
- public NBA datasets
- existing datasets from reference repository

The pipeline should separate:

Raw Data
→ Processed Data
→ Modeling Dataset

---

# 6. Feature Engineering

Only use information available before game start.

Data leakage must be prevented.

Potential features:

## Team Strength

- win percentage
- offensive rating
- defensive rating
- net rating
- average point differential


## Recent Form

Rolling features:

- last 5 games
- last 10 games
- last 20 games


Examples:

home_recent_win_pct
away_recent_win_pct
home_net_rating
away_net_rating

Prefer matchup difference features:

home_feature - away_feature

Examples:

net_rating_diff
win_pct_diff
rest_days_diff

---

# 7. Modeling

Implement models progressively.

## Baseline

Required:

1. Majority class baseline
2. Always predict home team baseline


## Model 1

Logistic Regression

Purpose:

- interpretable baseline
- probability prediction
- understand feature impact


## Model 2

XGBoost Classifier

Purpose:

- nonlinear feature interactions
- stronger predictive model

---

# 8. Evaluation

Do NOT use random train-test split.

Use time-based validation.

Example:

Train:
2018-19 ~ 2023-24
Validation:
2024-25
Test:
2025-26

Required metrics:

## Accuracy

Prediction correctness.

## ROC-AUC

Ranking ability.

## Log Loss

Probability quality.

## Brier Score

Calibration quality.

---

# 9. Data Leakage Rules

Strictly avoid:

- future game information
- final season statistics
- post-game statistics
- current game result information

Rolling statistics must only use previous completed games.

Example:

Correct:

previous 10 games before current game

Incorrect:

season average including current game

---

# 10. Deliverables

The final project should contain:

## Code

- reusable Python modules
- training pipeline
- prediction pipeline


## Analysis

- EDA notebook
- feature analysis
- model comparison
- final evaluation


## Documentation

README should include:

- problem definition
- data source
- methodology
- validation strategy
- results
- limitations
- future improvements

---

# 11. Success Criteria

The project is successful if:

- pipeline is reproducible
- no data leakage exists
- models outperform reasonable baselines
- probability predictions are evaluated
- results can be explained clearly

The emphasis is methodology quality, not maximizing accuracy.