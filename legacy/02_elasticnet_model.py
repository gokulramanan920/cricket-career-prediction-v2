"""
02_elasticnet_model.py
======================
Format-specific ElasticNet regression models for cricket career projection.

Pipeline overview
-----------------
1. Load training rows produced by 01_create_training_rows.py
2. Temporal holdout split: players whose debut year >= 2017 are NEVER seen
   during training or hyperparameter search (debut year derived from first
   innings date in the innings CSV)
3. GroupKFold(n_splits=5) — all rows for a single player always land in the
   same fold, preventing player-level data leakage between train and val
4. Pipeline: SimpleImputer(median) → StandardScaler → ElasticNetCV
5. Evaluate on train / val / holdout with full metric suite
6. Coefficient analysis — shows which features survive L1 regularisation

Leakage safeguards
------------------
- Holdout players (debut >= 2017) never appear in any training fold
- GroupKFold ensures no player straddles train and validation
- All expanding-window features in the source data used shift(1), so
  history.iloc[-1] cannot see the future innings being predicted

MASE interpretation
-------------------
  Naive baseline: predict career_avg_to_date for every row
  MASE < 1.0 → model beats the naive "just use career average" baseline
  MASE > 1.0 → model is worse than the trivial baseline (something is wrong)

ElasticNet hyperparameter interpretation
-----------------------------------------
  l1_ratio → 1.0 : pure Lasso — sparse solution, a few features dominate
  l1_ratio → 0.1 : ridge-like  — many features contribute a little
  alpha controls overall regularisation strength
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd

from sklearn.linear_model import ElasticNetCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error

warnings.filterwarnings("ignore", category=UserWarning)

# ── Path setup ────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from exploratory_data_analysis.data_prep import load_enriched


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_COLS = [
    # Career quality signals
    "career_avg_to_date",
    "career_hundreds_to_date",
    "career_fifties_to_date",
    "conversion_rate",
    "career_boundary_rate",
    "career_sr_to_date",
    "career_runs_to_date",
    "career_innings_to_date",

    # Recent form (corrected rolling averages)
    "rolling_avg_last_5",
    "rolling_avg_last_10",
    "rolling_avg_last_20",
    "form_delta_20_vs_career",

    # Context delta features
    "home_away_delta",
    "captain_delta",
    "tournament_delta",
    "tier1_delta",
    "win_loss_delta",

    # Player attributes
    "bat_hand_encoded",
    "age_at_obs",
    "avg_batting_position",
    "pos_stability_last_20",

    # Recent context (last 5 innings)
    "recent_opposition_tier",
    "recent_is_captain",
    "had_recent_layoff",
]

TARGET_COL = "target_avg_20"


# ─────────────────────────────────────────────────────────────────────────────
# Debut year derivation
# ─────────────────────────────────────────────────────────────────────────────

def get_debut_years(formats=("test", "odi", "t20i")) -> dict:
    """
    Derive each player's debut year per format from the innings data.

    master_player_pool.csv is not yet present in the repo, so we compute
    debut year as the calendar year of each player's first batted innings.

    Returns a dict: {player_id: debut_year} using the earliest debut
    across all formats the player appears in.
    """
    debut_years = {}

    for fmt in formats:
        print(f"  Loading innings data to derive debut years — {fmt.upper()}")
        df = load_enriched(fmt)
        # Work on batted innings only; sort to get first innings
        batted = df[df["did_not_bat"] == 0].copy()
        batted["start_date"] = pd.to_datetime(batted["start_date"], errors="coerce")
        batted = batted.dropna(subset=["start_date"])

        first_innings = (
            batted.sort_values("start_date")
            .groupby("player_id")["start_date"]
            .min()
        )

        for pid, date in first_innings.items():
            year = date.year
            # Keep the earliest debut year across all formats for each player
            if pid not in debut_years or year < debut_years[pid]:
                debut_years[pid] = year

    return debut_years


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model(
    y_true: pd.Series,
    y_pred: np.ndarray,
    naive_pred: pd.Series,
    split_name: str,
) -> dict:
    """
    Compute and print a full metric suite.

    Parameters
    ----------
    y_true      : ground-truth target values
    y_pred      : model predictions
    naive_pred  : career_avg_to_date (naive baseline for MASE)
    split_name  : label for printing (e.g. "TEST — Val")
    """
    y_true_arr  = np.array(y_true, dtype=float)
    y_pred_arr  = np.array(y_pred, dtype=float)
    naive_arr   = np.array(naive_pred, dtype=float)

    r2         = r2_score(y_true_arr, y_pred_arr)
    mae        = mean_absolute_error(y_true_arr, y_pred_arr)

    # MAPE: clip denominator at 1 to avoid division by ~0 for ducks
    mape       = np.mean(np.abs((y_true_arr - y_pred_arr)
                                / np.clip(y_true_arr, 1, None)))

    # SMAPE: symmetric — treats over- and under-prediction equally
    smape      = np.mean(
        np.abs(y_pred_arr - y_true_arr)
        / ((np.abs(y_true_arr) + np.abs(y_pred_arr)) / 2)
    )

    within_20  = np.mean(
        np.abs((y_true_arr - y_pred_arr)
               / np.clip(y_true_arr, 1, None)) <= 0.20
    )
    bias       = np.mean(y_pred_arr - y_true_arr)

    # MASE: model MAE relative to naive (career average) MAE
    naive_mae  = mean_absolute_error(y_true_arr, naive_arr)
    mase       = mae / max(naive_mae, 1e-8)

    print(f"\n  {split_name}:")
    print(f"    R²:          {r2:.4f}")
    print(f"    MAE:         {mae:.3f}")
    print(f"    MAPE:        {mape:.4f}  ({mape*100:.1f}%)")
    print(f"    SMAPE:       {smape:.4f}")
    print(f"    Within 20%:  {within_20:.4f}  ({within_20*100:.1f}%)")
    print(f"    Bias:        {bias:+.3f}")
    print(f"    MASE:        {mase:.4f}  "
          f"({'beats naive ✓' if mase < 1 else 'WORSE than naive ✗'})")

    return {
        "split":     split_name,
        "r2":        r2,
        "mae":       mae,
        "mape":      mape,
        "smape":     smape,
        "within_20": within_20,
        "bias":      bias,
        "mase":      mase,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Coefficient analysis
# ─────────────────────────────────────────────────────────────────────────────

def analyze_coefficients(pipeline: Pipeline, fmt_name: str) -> pd.DataFrame:
    """
    Print and save the ElasticNet coefficient table.

    Active features (non-zero coefficient) survived L1 regularisation.
    Zeroed features were deemed redundant or noisy by the regulariser.
    """
    # .ravel() ensures 1-D regardless of sklearn version (coef_ can be (1, n) in 1.9+)
    coefs = np.array(pipeline.named_steps["model"].coef_).ravel()

    if len(coefs) != len(FEATURE_COLS):
        print(f"  WARNING: coef_ length {len(coefs)} != FEATURE_COLS length "
              f"{len(FEATURE_COLS)} — truncating to min")
        min_len = min(len(coefs), len(FEATURE_COLS))
        coefs       = coefs[:min_len]
        feature_list = FEATURE_COLS[:min_len]
    else:
        feature_list = FEATURE_COLS

    coef_df = pd.DataFrame({
        "feature":     feature_list,
        "coefficient": coefs,
        "abs_coef":    np.abs(coefs),
    }).sort_values("abs_coef", ascending=False).reset_index(drop=True)

    nonzero = coef_df[coef_df["coefficient"] != 0]
    zeroed  = coef_df[coef_df["coefficient"] == 0]

    print(f"\n  {fmt_name.upper()} ElasticNet Coefficients:")
    print(f"    Active features:   {len(nonzero)}/{len(FEATURE_COLS)}")
    print(f"    Regularized to 0:  {len(zeroed)}")

    print(f"\n    Top 10 features by coefficient magnitude:")
    print(nonzero.head(10)[["feature", "coefficient"]].to_string(index=False))

    if len(zeroed) > 0:
        print(f"\n    Features regularized to zero:")
        print(f"    {zeroed['feature'].tolist()}")

    out_path = f"legacy/results/elasticnet_coefficients_{fmt_name}.csv"
    coef_df.to_csv(out_path, index=False)
    print(f"\n    Saved coefficients → {out_path}")

    return coef_df


# ─────────────────────────────────────────────────────────────────────────────
# Leakage check
# ─────────────────────────────────────────────────────────────────────────────

def check_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    fmt_name: str,
) -> None:
    """Assert that no player appears in both train and val/holdout."""
    train_ids   = set(train_df["player_id"])
    val_ids     = set(val_df["player_id"])
    holdout_ids = set(holdout_df["player_id"])

    train_val_overlap     = train_ids & val_ids
    train_holdout_overlap = train_ids & holdout_ids

    if train_val_overlap:
        raise ValueError(
            f"[{fmt_name.upper()}] LEAKAGE DETECTED: "
            f"{len(train_val_overlap)} players in both train and val: "
            f"{list(train_val_overlap)[:5]}"
        )
    if train_holdout_overlap:
        raise ValueError(
            f"[{fmt_name.upper()}] LEAKAGE DETECTED: "
            f"{len(train_holdout_overlap)} players in both train and holdout."
        )

    print(f"  Leakage check passed ✓  "
          f"(train: {len(train_ids)} players, "
          f"val: {len(val_ids)} players, "
          f"holdout: {len(holdout_ids)} players)")


# ─────────────────────────────────────────────────────────────────────────────
# Per-format training routine
# ─────────────────────────────────────────────────────────────────────────────

def train_format(
    fmt: str,
    debut_years: dict,
    all_metrics: list,
    all_holdout_preds: list,
) -> None:
    """
    Full training and evaluation pipeline for a single format.

    Parameters
    ----------
    fmt               : "test", "odi", or "t20i"
    debut_years       : {player_id: debut_year} from get_debut_years()
    all_metrics       : list to accumulate metric dicts (for summary table)
    all_holdout_preds : list to accumulate holdout prediction rows
    """
    print(f"\n{'='*65}")
    print(f"  FORMAT: {fmt.upper()}")
    print(f"{'='*65}")

    # ── Load pre-built training rows ──────────────────────────────────────
    rows_path = f"legacy/training_rows/training_rows_{fmt}.csv"
    if not os.path.exists(rows_path):
        raise FileNotFoundError(
            f"{rows_path} not found. Run 01_create_training_rows.py first."
        )

    training_rows = pd.read_csv(rows_path, dtype={"player_id": str})
    print(f"  Loaded {len(training_rows):,} training rows, "
          f"{training_rows['player_id'].nunique()} unique players")

    # ── Step 1: Temporal holdout split ────────────────────────────────────
    # Players who debuted in 2017 or later are held out entirely.
    # Their careers are shorter and more recent — they represent the
    # realistic "unseen future" scenario that the model must generalise to.
    training_rows["debut_year"] = training_rows["player_id"].map(debut_years)

    holdout_mask = training_rows["debut_year"] >= 2017
    train_val_df = training_rows[~holdout_mask].copy()
    holdout_df   = training_rows[holdout_mask].copy()

    print(f"  Train+val rows: {len(train_val_df):,}  "
          f"({train_val_df['player_id'].nunique()} players, debut < 2017)")
    print(f"  Holdout rows:   {len(holdout_df):,}  "
          f"({holdout_df['player_id'].nunique()} players, debut >= 2017)")

    if len(holdout_df) == 0:
        print("  WARNING: No holdout players found for this format. "
              "Debut year threshold may need adjustment.")

    # ── Step 2: Career stage stratification (diagnostic) ─────────────────
    # Mirrors Orioles-style career-stage awareness — we want each fold to
    # contain a mix of early, mid, and veteran career observations rather
    # than accidentally placing all rookies in one fold.
    # T20I uses looser bins because careers are shorter.
    if fmt == "t20i":
        stage_bins   = [0, 40, 70, 100, 9999]
    else:
        stage_bins   = [0, 60, 100, 150, 9999]
    stage_labels = ["early", "mid", "established", "veteran"]

    train_val_df["career_stage_bucket"] = pd.cut(
        train_val_df["observation_point"],
        bins=stage_bins,
        labels=stage_labels,
    )

    stage_dist = train_val_df["career_stage_bucket"].value_counts()
    print(f"\n  Career stage distribution in train+val:")
    for stage in stage_labels:
        n = stage_dist.get(stage, 0)
        print(f"    {stage:<12}: {n:>5} rows")

    # ── Step 3: GroupKFold — player never spans train/val ─────────────────
    # All rows for a single player (e.g. all 8 obs points for Root) land
    # in the same fold. This prevents the model from "learning Root's style"
    # in training and then predicting "Root" in validation.
    gkf   = GroupKFold(n_splits=5)
    folds = list(gkf.split(
        X=train_val_df,
        groups=train_val_df["player_id"]
    ))

    # Use fold 4 as held-out validation; folds 0-3 form training
    train_idx, val_idx = folds[4]
    train_df = train_val_df.iloc[train_idx].copy()
    val_df   = train_val_df.iloc[val_idx].copy()

    print(f"\n  Split sizes:")
    print(f"    Train:   {len(train_df):,} rows  "
          f"({train_df['player_id'].nunique()} players)")
    print(f"    Val:     {len(val_df):,} rows  "
          f"({val_df['player_id'].nunique()} players)")
    print(f"    Holdout: {len(holdout_df):,} rows  "
          f"({holdout_df['player_id'].nunique()} players)")

    # ── Leakage check ─────────────────────────────────────────────────────
    check_leakage(train_df, val_df, holdout_df, fmt)

    # ── Feature / target extraction ───────────────────────────────────────
    # Drop rows where target is NaN (shouldn't happen but guard anyway)
    train_df = train_df.dropna(subset=[TARGET_COL])
    val_df   = val_df.dropna(subset=[TARGET_COL])
    holdout_df = holdout_df.dropna(subset=[TARGET_COL])

    X_train = train_df[FEATURE_COLS]
    y_train = train_df[TARGET_COL]
    X_val   = val_df[FEATURE_COLS]
    y_val   = val_df[TARGET_COL]

    # ── Build and fit ElasticNet pipeline ─────────────────────────────────
    # SimpleImputer(median): handles NaN in context deltas (e.g. players who
    # never captained have NaN captain_delta — missingness is informative
    # and the median fill preserves the feature rather than dropping the row)
    #
    # StandardScaler: essential for ElasticNet; without it, features on
    # different scales get unfairly penalised by the regulariser
    #
    # ElasticNetCV: exhaustive search over alpha and l1_ratio with 5-fold CV
    # inside training data only — never sees val or holdout

    print(f"\n  Fitting ElasticNetCV (this may take a minute)...")

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("model",   ElasticNetCV(
            l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 1.0],
            alphas=np.logspace(-4, 2, 50),
            cv=5,
            max_iter=10000,
            random_state=42,
        )),
    ])

    pipeline.fit(X_train, y_train)

    # Print selected hyperparameters
    model    = pipeline.named_steps["model"]
    alpha_   = model.alpha_
    l1_ratio_= model.l1_ratio_

    print(f"  Selected alpha:    {alpha_:.6f}")
    print(f"  Selected l1_ratio: {l1_ratio_:.2f}  "
          f"({'pure Lasso (sparse)' if l1_ratio_ == 1.0 else 'ridge-like (dense)' if l1_ratio_ <= 0.3 else 'mixed ElasticNet'})")

    # ── Evaluate on all three splits ──────────────────────────────────────
    print(f"\n  Model performance:")

    # Naive baseline for each split: just predict career_avg_to_date
    # This is the minimum bar the model must clear to be useful

    # Training split
    y_pred_train = pipeline.predict(X_train)
    naive_train  = train_df["career_avg_to_date"].fillna(y_train.mean())
    train_metrics = evaluate_model(
        y_train, y_pred_train, naive_train,
        f"{fmt.upper()} — Train"
    )
    train_metrics.update({"format": fmt, "split": "train"})
    all_metrics.append(train_metrics)

    # Validation split
    y_pred_val = pipeline.predict(X_val)
    naive_val  = val_df["career_avg_to_date"].fillna(y_val.mean())
    val_metrics = evaluate_model(
        y_val, y_pred_val, naive_val,
        f"{fmt.upper()} — Val"
    )
    val_metrics.update({"format": fmt, "split": "val"})
    all_metrics.append(val_metrics)

    # Holdout split
    if len(holdout_df) > 0:
        X_holdout  = holdout_df[FEATURE_COLS]
        y_holdout  = holdout_df[TARGET_COL]
        y_pred_holdout = pipeline.predict(X_holdout)
        naive_holdout  = holdout_df["career_avg_to_date"].fillna(y_holdout.mean())

        holdout_metrics = evaluate_model(
            y_holdout, y_pred_holdout, naive_holdout,
            f"{fmt.upper()} — Holdout"
        )
        holdout_metrics.update({"format": fmt, "split": "holdout"})
        all_metrics.append(holdout_metrics)

        # Accumulate holdout predictions for error analysis
        holdout_pred_df = holdout_df[
            ["player_id", "player_name", "country", "format",
             "observation_point", "career_avg_to_date",
             TARGET_COL]
        ].copy()
        holdout_pred_df["predicted_avg_20"] = y_pred_holdout
        holdout_pred_df["error"]            = y_pred_holdout - y_holdout.values
        holdout_pred_df["abs_error"]        = np.abs(holdout_pred_df["error"])
        all_holdout_preds.append(holdout_pred_df)
    else:
        # No holdout data — record NaN row
        all_metrics.append({
            "format": fmt, "split": "holdout",
            "r2": np.nan, "mae": np.nan, "mape": np.nan,
            "smape": np.nan, "within_20": np.nan,
            "bias": np.nan, "mase": np.nan,
        })
        print(f"\n  {fmt.upper()} — Holdout: NO DATA (no players debuting >= 2017)")

    # ── Coefficient analysis ──────────────────────────────────────────────
    analyze_coefficients(pipeline, fmt)


# ─────────────────────────────────────────────────────────────────────────────
# Summary table
# ─────────────────────────────────────────────────────────────────────────────

def print_summary_table(all_metrics: list) -> pd.DataFrame:
    """Print formatted summary table across all formats and splits."""
    metrics_df = pd.DataFrame(all_metrics)

    # Re-order rows: test/odi/t20i × train/val/holdout
    fmt_order   = {"test": 0, "odi": 1, "t20i": 2}
    split_order = {"train": 0, "val": 1, "holdout": 2}
    metrics_df["_fo"] = metrics_df["format"].map(fmt_order)
    metrics_df["_so"] = metrics_df["split"].map(split_order)
    metrics_df = metrics_df.sort_values(["_fo", "_so"]).drop(
        columns=["_fo", "_so"], errors="ignore"
    )

    print(f"\n{'='*80}")
    print(f"  FINAL SUMMARY")
    print(f"{'='*80}")
    header = f"{'FORMAT':<6}  {'SPLIT':<8}  {'R²':>7}  {'MAE':>6}  "
    header += f"{'MAPE':>7}  {'SMAPE':>7}  {'WITHIN_20%':>10}  {'MASE':>7}"
    print(f"\n  {header}")
    print(f"  {'-'*len(header)}")

    for _, row in metrics_df.iterrows():
        split_label = row.get("split_label", row.get("split", ""))
        line = (
            f"  {row['format']:<6}  "
            f"{row.get('split', ''):<8}  "
            f"{row['r2']:>7.4f}  "
            f"{row['mae']:>6.3f}  "
            f"{row['mape']:>7.4f}  "
            f"{row['smape']:>7.4f}  "
            f"{row['within_20']:>10.4f}  "
            f"{row['mase']:>7.4f}"
        )
        print(line)

    return metrics_df


# ─────────────────────────────────────────────────────────────────────────────
# Main entrypoint
# ─────────────────────────────────────────────────────────────────────────────

def main():
    os.makedirs("legacy/results", exist_ok=True)

    # ── Derive debut years from innings data ──────────────────────────────
    # master_player_pool.csv not yet present; compute from first batted innings
    print("Deriving player debut years from innings data...")
    debut_years = get_debut_years(formats=["test", "odi", "t20i"])
    print(f"  Found debut years for {len(debut_years):,} unique players")

    debut_yr_series = pd.Series(debut_years)
    holdout_count   = (debut_yr_series >= 2017).sum()
    print(f"  Players debuting >= 2017 (holdout pool): {holdout_count}")
    print(f"  Debut year range: {debut_yr_series.min()} – {debut_yr_series.max()}")

    # ── Train one model per format ────────────────────────────────────────
    all_metrics       = []
    all_holdout_preds = []

    for fmt in ["test", "odi", "t20i"]:
        train_format(fmt, debut_years, all_metrics, all_holdout_preds)

    # ── Final summary table ───────────────────────────────────────────────
    metrics_df = print_summary_table(all_metrics)

    # Save metrics summary
    metrics_save = []
    for m in all_metrics:
        metrics_save.append({
            "format":    m["format"],
            "split":     m["split"],
            "r2":        m.get("r2", np.nan),
            "mae":       m.get("mae", np.nan),
            "mape":      m.get("mape", np.nan),
            "smape":     m.get("smape", np.nan),
            "within_20": m.get("within_20", np.nan),
            "bias":      m.get("bias", np.nan),
            "mase":      m.get("mase", np.nan),
        })
    pd.DataFrame(metrics_save).to_csv(
        "legacy/results/elasticnet_metrics_summary.csv", index=False
    )
    print("\n  Saved → legacy/results/elasticnet_metrics_summary.csv")

    # Save holdout predictions for downstream error analysis
    if all_holdout_preds:
        holdout_all = pd.concat(all_holdout_preds, ignore_index=True)
        holdout_all.to_csv(
            "legacy/results/elasticnet_predictions_holdout.csv", index=False
        )
        print("  Saved → legacy/results/elasticnet_predictions_holdout.csv")

    print(f"\n{'='*65}")
    print("  All models trained and results saved.")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    main()
