"""
01_create_training_rows.py
==========================
Builds one training row per observation point per player for all three
cricket formats (Test, ODI, T20I).

Observation point logic:
  - Start at innings min_obs (default 40) — enough career history to be
    meaningful; players below this threshold are skipped entirely
  - Step forward every `step` innings (default 20)
  - Stop when fewer than `target_window` innings remain to serve as target
  - Example — player with 200 batted innings: obs at 40, 60, 80, ..., 180

For each observation point:
  - history = all batted innings up to (but not including) obs_point+1
  - future  = the next target_window batted innings
  - Features come from history.iloc[-1] (leakage-free — all expanding
    windows in the bulk pull used shift(1))
  - Additional context split-averages are computed from full history
  - Target is future_runs / (future_innings - future_not_outs) using the
    correct cricket average formula

Outputs
-------
  legacy/training_rows/training_rows_test.csv
  legacy/training_rows/training_rows_odi.csv
  legacy/training_rows/training_rows_t20i.csv
"""

import os
import sys
import numpy as np
import pandas as pd

# ── Path setup: allow imports from project root ───────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from exploratory_data_analysis.data_prep import load_enriched


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def cricket_avg(innings: pd.DataFrame) -> float:
    """
    Batting average using the cricket formula: runs / dismissals.
    Returns NaN when there are no innings, so missingness stays informative.
    """
    if innings.empty:
        return np.nan
    dismissals = max(len(innings) - innings["not_out"].sum(), 1)
    return innings["runs_clean"].sum() / dismissals


# ─────────────────────────────────────────────────────────────────────────────
# Core function
# ─────────────────────────────────────────────────────────────────────────────

def create_training_rows(
    df: pd.DataFrame,
    fmt_name: str,
    min_obs: int = 40,
    step: int = 20,
    target_window: int = 20,
) -> pd.DataFrame:
    """
    Create one training row per observation point per player.

    Parameters
    ----------
    df            : Enriched DataFrame from load_enriched()
    fmt_name      : Format string ("test", "odi", "t20i") — stored in output
    min_obs       : Minimum batted innings before first observation point
    step          : Stride between observation points (innings)
    target_window : Number of future innings forming the prediction target

    Returns
    -------
    pd.DataFrame of training rows
    """

    # Work only on innings where the player actually batted
    # DNBs are excluded because they carry no batting information
    batted_all = df[df["did_not_bat"] == 0].copy()

    rows = []
    player_ids = batted_all["player_id"].unique()

    for pid in player_ids:
        player_df = (
            batted_all[batted_all["player_id"] == pid]
            .sort_values("career_innings_num")
            .reset_index(drop=True)
        )

        n_innings = len(player_df)

        # Skip players who don't have enough innings to form even one obs point
        # with a full target window
        if n_innings < min_obs + target_window:
            continue

        # Observation points: min_obs, min_obs+step, ..., up to last point
        # where a full target_window of innings still remain
        max_obs = n_innings - target_window  # last valid obs index (exclusive on future)
        obs_points = range(min_obs, max_obs + 1, step)

        for obs_point in obs_points:
            history = player_df.iloc[:obs_point]       # innings 0 → obs_point-1
            future  = player_df.iloc[obs_point:obs_point + target_window]  # next 20

            # ── Last row carries all expanding-window features ────────────
            # These were computed with shift(1) in the bulk pull so they
            # reflect career state *before* the current innings — no leakage
            last = history.iloc[-1]

            career_avg_to_date = last.get("career_avg_to_date", np.nan)

            # ── Context split-averages from full history ──────────────────
            # These give the model information about how the batter performs
            # under different conditions — leakage-free because they only
            # use data from the history window

            tourn_mask  = history["tournament_type"].isin(["WC", "CH", "AC"])

            # Cricket average (runs / dismissals) — NaN if no innings yet
            home_avg    = cricket_avg(history[history["venue_type"] == "home"])
            away_avg    = cricket_avg(history[history["venue_type"] == "away"])
            win_avg     = cricket_avg(history[history["match_result"] == "W"])
            loss_avg    = cricket_avg(history[history["match_result"] == "L"])
            tier1_avg   = cricket_avg(history[history["opposition_tier"] == 1])
            captain_avg = cricket_avg(history[history["is_captain"] == 1])
            non_cap_avg = cricket_avg(history[history["is_captain"] == 0])
            tourn_avg   = cricket_avg(history[tourn_mask])

            # Delta features: difference from career baseline
            # NaN propagates naturally — SimpleImputer handles it downstream
            home_away_delta  = home_avg - away_avg
            captain_delta    = captain_avg - non_cap_avg
            tournament_delta = tourn_avg - career_avg_to_date
            tier1_delta      = tier1_avg - career_avg_to_date
            win_loss_delta   = win_avg - loss_avg

            # ── Recent context: last 5 innings in history ─────────────────
            recent = history.iloc[-5:]
            recent_opposition_tier = recent["opposition_tier"].mean()
            recent_is_captain      = recent["is_captain"].mean()
            # had_recent_layoff: 1 if any layoff flag was set in last 5 innings
            had_recent_layoff      = int(recent["layoff_flag"].any())

            # ── Bat-hand encoding ─────────────────────────────────────────
            bat_hand = last.get("bat_hand", "RHB")
            bat_hand_encoded = 0 if bat_hand == "LHB" else 1  # LHB=0, RHB=1

            # ── Target computation — correct cricket average formula ───────
            # Standard average = runs / dismissals (not runs / innings)
            # This is the key fix: a not-out innings does not count as a
            # dismissal, so it inflates the denominator less
            future_runs       = future["runs_clean"].sum()
            future_not_outs   = future["not_out"].sum()
            future_innings    = len(future)
            future_dismissals = max(future_innings - future_not_outs, 1)
            target_avg_20     = round(future_runs / future_dismissals, 2)
            target_runs_20    = int(future_runs)

            # Cap target at 3× career average to dampen noise from hot-streak
            # tail windows — without capping, a player averaging 35 who scores
            # 1200 runs in 20 innings with 5 not-outs inflates the target to
            # ~171, which is unlearnable for a linear model
            if (
                not np.isnan(career_avg_to_date)
                and career_avg_to_date > 0
            ):
                cap = 3.0 * career_avg_to_date
                target_avg_20 = min(target_avg_20, cap)

            row = {
                # ── Identifiers (excluded from model features) ───────────
                "player_id":          pid,
                "player_name":        last.get("player_name", ""),
                "country":            last.get("country", ""),
                "format":             fmt_name,
                "observation_point":  obs_point,
                "start_date_at_obs":  last.get("start_date", pd.NaT),

                # ── Static / bio features ────────────────────────────────
                "bat_hand_encoded":     bat_hand_encoded,
                "age_at_obs":           last.get("age_at_innings", np.nan),
                "avg_batting_position": last.get("avg_batting_position", np.nan),

                # ── Expanding career features (from history.iloc[-1]) ────
                "career_avg_to_date":      career_avg_to_date,
                "career_runs_to_date":     last.get("career_runs_to_date", np.nan),
                "career_innings_to_date":  obs_point,   # = obs_point by definition
                "career_hundreds_to_date": last.get("career_hundreds_to_date", np.nan),
                "career_fifties_to_date":  last.get("career_fifties_to_date", np.nan),
                "conversion_rate":         last.get("conversion_rate", np.nan),
                "career_boundary_rate":    last.get("career_boundary_rate", np.nan),
                "career_sr_to_date":       last.get("career_sr_to_date", np.nan),
                "pos_stability_last_20":   last.get("pos_stability_last_20", np.nan),

                # ── Rolling form features (corrected via fix_rolling_averages) ──
                "rolling_avg_last_5":       last.get("rolling_avg_last_5", np.nan),
                "rolling_avg_last_10":      last.get("rolling_avg_last_10", np.nan),
                "rolling_avg_last_20":      last.get("rolling_avg_last_20", np.nan),
                "form_delta_20_vs_career":  last.get("form_delta_20_vs_career", np.nan),

                # ── Context delta features (computed from full history) ────
                "home_away_delta":   home_away_delta,
                "captain_delta":     captain_delta,
                "tournament_delta":  tournament_delta,
                "tier1_delta":       tier1_delta,
                "win_loss_delta":    win_loss_delta,

                # ── Recent context (last 5 innings of history) ────────────
                "recent_opposition_tier": recent_opposition_tier,
                "recent_is_captain":      recent_is_captain,
                "had_recent_layoff":      had_recent_layoff,

                # ── Targets ───────────────────────────────────────────────
                "target_avg_20":      target_avg_20,
                "target_runs_20":     target_runs_20,
                "target_innings_count": future_innings,
            }
            rows.append(row)

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Summary printer
# ─────────────────────────────────────────────────────────────────────────────

def print_training_summary(training_df: pd.DataFrame, fmt_name: str) -> None:
    """Print a concise summary of the training rows dataset."""
    n_rows    = len(training_df)
    n_players = training_df["player_id"].nunique()

    print(f"\n{fmt_name.upper()} training rows: {n_rows:,} rows, {n_players} unique players")

    # Observation point distribution buckets
    op = training_df["observation_point"]
    dist = {
        "40-60":   ((op >= 40) & (op <= 60)).sum(),
        "61-100":  ((op >= 61) & (op <= 100)).sum(),
        "101-150": ((op >= 101) & (op <= 150)).sum(),
        "150+":    (op > 150).sum(),
    }
    print("  Observation point distribution:")
    for bucket, count in dist.items():
        print(f"    {bucket:<8}: {count:>5} rows")

    # Target distribution
    tgt = training_df["target_avg_20"]
    print(f"  Target avg_20 stats: "
          f"mean={tgt.mean():.2f}, "
          f"median={tgt.median():.2f}, "
          f"std={tgt.std():.2f}, "
          f"min={tgt.min():.2f}, "
          f"max={tgt.max():.2f}")

    # Missing value summary for key features
    feature_cols = [
        "career_avg_to_date", "rolling_avg_last_20",
        "home_away_delta", "captain_delta", "tier1_delta",
    ]
    print("  Missing value rates for key features:")
    for col in feature_cols:
        if col in training_df.columns:
            pct = training_df[col].isna().mean() * 100
            print(f"    {col:<30}: {pct:.1f}% missing")


# ─────────────────────────────────────────────────────────────────────────────
# Main entrypoint
# ─────────────────────────────────────────────────────────────────────────────

def main():
    os.makedirs("legacy/training_rows", exist_ok=True)

    # T20I uses a tighter min_obs since the qualifying threshold is lower (30+)
    # and T20I careers are shorter on average
    FORMAT_CONFIG = {
        "test":  {"min_obs": 40, "step": 20, "target_window": 20},
        "odi":   {"min_obs": 40, "step": 20, "target_window": 20},
        "t20i":  {"min_obs": 30, "step": 20, "target_window": 20},
    }

    for fmt in ["test", "odi", "t20i"]:
        print(f"\n{'='*60}")
        print(f"  BUILDING TRAINING ROWS — {fmt.upper()}")
        print(f"{'='*60}")

        # load_enriched applies:
        #   1. Era-based opposition tier encoding
        #   2. Venue-to-country mapping
        #   3. Corrected rolling averages (cricket formula: runs/dismissals)
        df = load_enriched(fmt)

        cfg = FORMAT_CONFIG[fmt]
        training_df = create_training_rows(
            df,
            fmt_name=fmt,
            min_obs=cfg["min_obs"],
            step=cfg["step"],
            target_window=cfg["target_window"],
        )

        print_training_summary(training_df, fmt)

        out_path = f"legacy/training_rows/training_rows_{fmt}.csv"
        training_df.to_csv(out_path, index=False)
        print(f"\n  Saved → {out_path}")


if __name__ == "__main__":
    main()
