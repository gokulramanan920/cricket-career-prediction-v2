"""
validate_opposition_strength.py
===============================
Does opposition strength actually help predict runs?

Every value from add_opposition_and_era_features() is computed from
earlier dates only, so predicting each innings from it is a genuine
out-of-sample test — no train/test split needed for the nested models.

Part 1 — Nested models (default parameters), scored on innings from
SCORE_FROM[fmt] onward. Each model predicts runs for one innings:
  (a) era          → era_rpi
  (b) skill        → batter_skill_avg × batter_dismissal_prob
  (c) + conditions → (b) × cond_factor
  (d) + opposition → (c) ÷ opp_strength_avg^β          (= expected_runs)
  (e) + old tiers  → (c) × hand-coded tier multiplier, fitted on innings
                     before SCORE_FROM (the tiers also had hindsight)

Metrics:
  poisson_dev   → mean Poisson deviance per innings (lower is better)
  skill_vs_era  → 1 - poisson_dev / poisson_dev(a)
  block20_mae   → MAE of runs summed over consecutive 20-innings blocks
  pred_vs_actual→ Σ predicted ÷ Σ actual (1.0 = unbiased)
Plus a player-bootstrap 95% CI for (d) vs (c) and (d) vs (e), and a
calibration table of actual ÷ predicted by opposition strength decile.

Part 2 — Tuning. Optuna searches the half-lives, main shrinkage weights
and calibration exponent β on [SCORE_FROM, CONFIRM_FROM), then the tuned
and current settings (resolve_params) are compared on innings from
CONFIRM_FROM onward. Tuned settings are only recommended if they win on
that later period; adopted ones go into FORMAT_PARAMS in
data_pipeline/opposition_strength.py.

Outputs
-------
  modeling/results/opposition_strength_nested_{fmt}.csv
  modeling/results/opposition_strength_calibration_{fmt}.csv
  modeling/results/opposition_strength_tuning.csv
"""

import os
import sys

import numpy as np
import optuna
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from data_pipeline.config_venues import encode_match_country
from data_pipeline.opposition_strength import (
    add_opposition_and_era_features,
    resolve_params,
)
from exploratory_data_analysis.data_prep import mark_absent_innings_as_dnb
from legacy.config_opposition import encode_opposition_tier_column

RESULTS_DIR = os.path.join(PROJECT_ROOT, "modeling", "results")

# T20Is only start in 2005, so their windows start later
SCORE_FROM   = {"test": 1990, "odi": 1990, "t20i": 2012}
CONFIRM_FROM = {"test": 2010, "odi": 2010, "t20i": 2019}

N_TRIALS     = 80
N_BOOTSTRAP  = 500
BLOCK_SIZE   = 20

# Search space for tuning: (low, high, sample on log scale?)
SEARCH_SPACE = {
    "half_life_days_opposition":         (180, 3650, True),
    "half_life_days_conditions":         (365, 5475, True),
    "half_life_days_batter":             (365, 5475, True),
    "batter_avg_prior_dismissals":       (2, 40, True),
    "opp_team_prior_dismissals":         (10, 400, True),
    "opp_team_region_prior_dismissals":  (5, 300, True),
    "cond_region_home_prior_dismissals": (20, 600, True),
    "opp_strength_exponent":             (0.2, 1.3, False),
}


# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────

def load_base_innings(fmt: str) -> pd.DataFrame:
    """
    Raw innings with only what add_opposition_and_era_features() needs.
    Lighter than load_enriched(), which matters when tuning reruns the pass
    dozens of times.
    """
    path = os.path.join(PROJECT_ROOT, f"data/innings_profiles/all_players_{fmt}.csv")
    df = pd.read_csv(path, dtype={"player_id": str, "inns_num": str}, low_memory=False)
    df["start_date"] = pd.to_datetime(df["start_date"], errors="coerce")
    df["match_year"] = df["start_date"].dt.year
    df = mark_absent_innings_as_dnb(df)
    df = encode_match_country(df)
    return encode_opposition_tier_column(df, fmt)


def batted_in_window(df: pd.DataFrame, start_year: int, end_year: int = None) -> pd.DataFrame:
    """Batted innings with start_year <= year (< end_year), in career order."""
    year = df["start_date"].dt.year
    in_window = (df["did_not_bat"] == 0) & df["runs_clean"].notna() & (year >= start_year)
    if end_year is not None:
        in_window &= year < end_year
    return (df[in_window]
            .sort_values(["player_id", "start_date", "career_innings_num"])
            .copy())


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def poisson_deviance(actual: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Per-innings Poisson deviance; the y·log(y/μ) term is 0 when y = 0."""
    predicted = np.clip(predicted, 1e-6, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_term = np.where(actual > 0, actual * np.log(actual / predicted), 0.0)
    return 2 * (log_term - (actual - predicted))


def block_sum_mae(innings: pd.DataFrame, pred_col: str) -> float:
    """MAE of runs summed over each player's consecutive 20-innings blocks."""
    block_id = innings.groupby("player_id").cumcount() // BLOCK_SIZE
    blocks = innings.groupby([innings["player_id"], block_id]).agg(
        actual=("runs_clean", "sum"),
        predicted=(pred_col, "sum"),
        n=("runs_clean", "size"),
    )
    full_blocks = blocks[blocks["n"] == BLOCK_SIZE]
    return float((full_blocks["actual"] - full_blocks["predicted"]).abs().mean())


def bootstrap_deviance_gain(innings: pd.DataFrame, better_col: str,
                            baseline_col: str, seed: int = 0) -> tuple:
    """
    Mean per-innings deviance reduction of better_col over baseline_col,
    with a 95% CI from resampling players (keeps each career intact).
    Positive = better_col predicts better.
    """
    actual = innings["runs_clean"].to_numpy(float)
    gain = (poisson_deviance(actual, innings[baseline_col].to_numpy(float)) -
            poisson_deviance(actual, innings[better_col].to_numpy(float)))
    per_player = (pd.DataFrame({"player_id": innings["player_id"].to_numpy(), "gain": gain})
                  .groupby("player_id")["gain"].agg(["sum", "size"]))
    gain_sums = per_player["sum"].to_numpy()
    counts = per_player["size"].to_numpy()

    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(per_player), size=(N_BOOTSTRAP, len(per_player)))
    resampled = gain_sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    low, high = np.percentile(resampled, [2.5, 97.5])
    return gain.mean(), low, high


# ─────────────────────────────────────────────────────────────────────────────
# Part 1 — Nested models
# ─────────────────────────────────────────────────────────────────────────────

def add_nested_predictions(df: pd.DataFrame, fmt: str) -> pd.DataFrame:
    """Adds pred_a … pred_e (predicted runs per innings) to every row."""
    df = df.copy()
    df["pred_a_era"]        = df["era_rpi"]
    df["pred_b_skill"]      = df["batter_skill_avg"] * df["batter_dismissal_prob"]
    df["pred_c_conditions"] = df["pred_b_skill"] * df["cond_factor"]
    # The module's own prediction: (c) ÷ opp_strength_avg^β
    df["pred_d_opposition"] = df["expected_runs"]

    # Old tiers: how much batters over/under-scored (c) against each tier
    # before the scoring window — a fixed multiplier per tier
    fit = batted_in_window(df, start_year=0, end_year=SCORE_FROM[fmt])
    tier_multiplier = (fit.groupby("opposition_tier")["runs_clean"].sum() /
                       fit.groupby("opposition_tier")["pred_c_conditions"].sum())
    df["pred_e_old_tiers"] = (df["pred_c_conditions"] *
                              df["opposition_tier"].map(tier_multiplier).fillna(1.0))
    return df


NESTED_MODELS = {
    "pred_a_era":        "(a) era average",
    "pred_b_skill":      "(b) + batter skill",
    "pred_c_conditions": "(c) + conditions",
    "pred_d_opposition": "(d) + opp_strength^β",
    "pred_e_old_tiers":  "(e) (c) + old tiers",
}


def score_nested_models(innings: pd.DataFrame) -> pd.DataFrame:
    actual = innings["runs_clean"].to_numpy(float)
    era_deviance = poisson_deviance(actual, innings["pred_a_era"].to_numpy(float)).mean()
    rows = []
    for col, label in NESTED_MODELS.items():
        deviance = poisson_deviance(actual, innings[col].to_numpy(float)).mean()
        rows.append({
            "model":          label,
            "poisson_dev":    deviance,
            "skill_vs_era":   1 - deviance / era_deviance,
            "block20_mae":    block_sum_mae(innings, col),
            "pred_vs_actual": innings[col].sum() / actual.sum(),
        })
    return pd.DataFrame(rows)


def calibration_by_strength(innings: pd.DataFrame) -> pd.DataFrame:
    """Actual ÷ predicted by opp_strength_avg decile — flat at 1.0 is ideal."""
    decile = pd.qcut(innings["opp_strength_avg"], 10, labels=False, duplicates="drop")
    grouped = innings.groupby(decile)
    return pd.DataFrame({
        "mean_opp_strength":           grouped["opp_strength_avg"].mean(),
        "innings":                     grouped.size(),
        "actual_vs_pred_c_conditions": grouped["runs_clean"].sum() / grouped["pred_c_conditions"].sum(),
        "actual_vs_pred_d_opposition": grouped["runs_clean"].sum() / grouped["pred_d_opposition"].sum(),
    }).rename_axis("strength_decile")


def run_nested_validation(fmt: str, base: pd.DataFrame) -> None:
    df = add_nested_predictions(add_opposition_and_era_features(base, fmt), fmt)
    innings = batted_in_window(df, SCORE_FROM[fmt])

    print(f"\n{'='*72}\n{fmt.upper()} — nested models, innings {SCORE_FROM[fmt]}+ "
          f"({len(innings):,} innings, {innings['player_id'].nunique()} players)\n{'='*72}")
    nested = score_nested_models(innings)
    print(nested.round(4).to_string(index=False))

    for better, baseline, label in [
        ("pred_d_opposition", "pred_c_conditions", "opp_strength vs none"),
        ("pred_d_opposition", "pred_e_old_tiers",  "opp_strength vs old tiers"),
        ("pred_c_conditions", "pred_b_skill",      "conditions vs none"),
    ]:
        mean_gain, low, high = bootstrap_deviance_gain(innings, better, baseline)
        verdict = "helps" if low > 0 else ("hurts" if high < 0 else "not distinguishable")
        print(f"  {label:<26} deviance gain {mean_gain:+.4f}  "
              f"95% CI [{low:+.4f}, {high:+.4f}]  → {verdict}")

    calibration = calibration_by_strength(innings)
    print("\n  Calibration by opposition strength decile (1.0 = calibrated):")
    print(calibration.round(3).to_string())

    os.makedirs(RESULTS_DIR, exist_ok=True)
    nested.to_csv(os.path.join(RESULTS_DIR, f"opposition_strength_nested_{fmt}.csv"), index=False)
    calibration.to_csv(os.path.join(RESULTS_DIR, f"opposition_strength_calibration_{fmt}.csv"))


# ─────────────────────────────────────────────────────────────────────────────
# Part 2 — Tuning
# ─────────────────────────────────────────────────────────────────────────────

def expected_runs_deviance(base: pd.DataFrame, fmt: str, params: dict,
                           start_year: int, end_year: int = None) -> tuple:
    """Mean Poisson deviance of expected_runs in the window, plus the scored innings."""
    df = add_opposition_and_era_features(base, fmt, params)
    innings = batted_in_window(df, start_year, end_year)
    deviance = poisson_deviance(innings["runs_clean"].to_numpy(float),
                                innings["expected_runs"].to_numpy(float)).mean()
    return deviance, innings


def tune_format(fmt: str, base: pd.DataFrame) -> dict:
    # "current" = what the module uses today for this format
    current = resolve_params(fmt)

    def objective(trial):
        params = {name: trial.suggest_float(name, low, high, log=log_scale)
                  for name, (low, high, log_scale) in SEARCH_SPACE.items()}
        deviance, _ = expected_runs_deviance(base, fmt, params,
                                             SCORE_FROM[fmt], CONFIRM_FROM[fmt])
        return deviance

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.enqueue_trial({name: current[name] for name in SEARCH_SPACE})
    study.optimize(objective, n_trials=N_TRIALS)

    tuned = study.best_params
    tune_default = study.trials[0].value

    # Confirm on later innings the search never saw
    confirm_default, default_innings = expected_runs_deviance(
        base, fmt, {}, CONFIRM_FROM[fmt])
    confirm_tuned, tuned_innings = expected_runs_deviance(
        base, fmt, tuned, CONFIRM_FROM[fmt])
    paired = default_innings[["player_id", "runs_clean"]].assign(
        pred_default=default_innings["expected_runs"].to_numpy(),
        pred_tuned=tuned_innings["expected_runs"].to_numpy(),
    )
    mean_gain, low, high = bootstrap_deviance_gain(paired, "pred_tuned", "pred_default")
    adopt = low > 0

    print(f"\n{fmt.upper()} tuning — {N_TRIALS} trials on "
          f"{SCORE_FROM[fmt]}–{CONFIRM_FROM[fmt] - 1}, confirmed on {CONFIRM_FROM[fmt]}+")
    print(f"  tune window deviance:    current {tune_default:.4f} → tuned {study.best_value:.4f}")
    print(f"  confirm window deviance: current {confirm_default:.4f} → tuned {confirm_tuned:.4f}"
          f"  (gain 95% CI [{low:+.4f}, {high:+.4f}])")
    print(f"  → {'ADOPT tuned settings' if adopt else 'keep current settings (no confirmed gain)'}")
    for name in SEARCH_SPACE:
        print(f"    {name:<36} current {current[name]:>8.2f}   tuned {tuned[name]:>8.2f}")

    return {
        "format": fmt,
        "tune_deviance_default": tune_default,
        "tune_deviance_tuned": study.best_value,
        "confirm_deviance_default": confirm_default,
        "confirm_deviance_tuned": confirm_tuned,
        "confirm_gain_ci_low": low,
        "confirm_gain_ci_high": high,
        "adopt": adopt,
        **{f"tuned_{name}": value for name, value in tuned.items()},
    }


def main():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    pd.set_option("display.width", 200)

    tuning_rows = []
    for fmt in ["test", "odi", "t20i"]:
        base = load_base_innings(fmt)
        run_nested_validation(fmt, base)
        tuning_rows.append(tune_format(fmt, base))

    pd.DataFrame(tuning_rows).to_csv(
        os.path.join(RESULTS_DIR, "opposition_strength_tuning.csv"), index=False)
    print(f"\nSaved results → {RESULTS_DIR}")


if __name__ == "__main__":
    main()
