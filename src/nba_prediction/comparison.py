from __future__ import annotations

import numpy as np
import pandas as pd

from nba_prediction.evaluation import evaluate_predictions


def build_strategy_comparison(
    y_true: pd.Series,
    prediction_probabilities: dict[str, np.ndarray],
    strategy_probabilities: dict[str, dict[str, object]] | None = None,
) -> pd.DataFrame:
    """Compare deployable models with simple decision rules and an oracle upper bound."""
    strategies = {
        "bet_home_team": {
            "description": "Always choose the home team.",
            "deployable": True,
            "probabilities": np.ones(len(y_true), dtype=float),
        },
        "bet_actual_winning_team_oracle": {
            "description": "Always choose the actual winner. This is a non-deployable upper bound.",
            "deployable": False,
            "probabilities": y_true.to_numpy(dtype=float),
        },
    }
    if strategy_probabilities:
        strategies.update(strategy_probabilities)
    for name, probabilities in prediction_probabilities.items():
        if name == "home_team_baseline":
            continue
        strategies[f"model_{name}"] = {
            "description": f"Choose home team when {name} predicts P(home_win) >= 0.50.",
            "deployable": True,
            "probabilities": probabilities,
        }

    rows = []
    for name, strategy in strategies.items():
        probabilities = np.asarray(strategy["probabilities"], dtype=float)
        metrics = evaluate_predictions(y_true, probabilities)
        rows.append(
            {
                "strategy": name,
                "deployable": strategy["deployable"],
                "description": strategy["description"],
                **metrics,
            }
        )

    comparison = pd.DataFrame(rows)
    return comparison.sort_values(["accuracy", "log_loss"], ascending=[False, True]).reset_index(drop=True)


def write_comparison_summary(
    comparison: pd.DataFrame,
    output_path: str,
    holdout_games: int,
    min_reliable_holdout_games: int = 200,
) -> None:
    deployable = comparison[comparison["deployable"]].sort_values(
        ["accuracy", "log_loss"], ascending=[False, True]
    )
    best = deployable.iloc[0]
    oracle = comparison.loc[comparison["strategy"] == "bet_actual_winning_team_oracle"].iloc[0]
    home = comparison.loc[comparison["strategy"] == "bet_home_team"].iloc[0]
    higher_win_pct = comparison.loc[comparison["strategy"] == "bet_higher_win_pct_else_home"]
    is_small_sample = holdout_games < min_reliable_holdout_games

    if is_small_sample:
        headline = (
            f"This run evaluated only {holdout_games} holdout games, below the "
            f"{min_reliable_holdout_games}-game reliability threshold. Treat the table as a pipeline "
            "smoke test, not as evidence of real predictive skill."
        )
        best_text = (
            f"`{best['strategy']}` has the highest deployable accuracy in this small run "
            f"({best['accuracy']:.3f}), but this result is statistically unstable."
        )
    else:
        headline = (
            f"Among deployable strategies, `{best['strategy']}` performed best on this holdout "
            f"with accuracy {best['accuracy']:.3f}, ROC-AUC {best['roc_auc']:.3f}, "
            f"log loss {best['log_loss']:.3f}, and Brier score {best['brier_score']:.3f}."
        )
        best_text = (
            "This result can be interpreted as a chronological holdout comparison, subject to the "
            "usual limits of the data source, features, and sample period."
        )

    lines = [
        "# Strategy Comparison Conclusion",
        "",
        "This comparison treats each row as an outcome-selection rule, not as a betting-profit system.",
        "No odds, stake sizing, expected value, or bankroll logic is used.",
        "",
        "## Headline",
        "",
        headline,
        "",
        best_text,
        "",
        (
            f"The always-home rule reached accuracy {home['accuracy']:.3f}. "
            "It is a useful baseline because NBA home-court advantage is real, but it does not use team form."
        ),
        "",
        *(
            [
                (
                    f"The higher-win-percentage rule reached accuracy {higher_win_pct.iloc[0]['accuracy']:.3f}. "
                    "It chooses the team with the better pregame win percentage and uses home as the tie-break."
                ),
                "",
            ]
            if not higher_win_pct.empty
            else []
        ),
        (
            f"The actual-winning-team oracle reached accuracy {oracle['accuracy']:.3f}. "
            "This row is only a sanity-check upper bound because it uses the answer after the game is played."
        ),
        "",
        "## Full Comparison",
        "",
        comparison.to_markdown(index=False),
        "",
        "## Interpretation",
        "",
        "A model is useful only if it beats simple deployable baselines under chronological validation.",
        "Tiny holdout sets can produce extreme scores, including perfect accuracy, by chance.",
        "The oracle should never be interpreted as an available strategy.",
    ]
    with open(output_path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))
