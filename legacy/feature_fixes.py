# data_pipeline/feature_fixes.py
# Standalone feature corrections — no scraping dependencies
import pandas as pd
import numpy as np


def fix_rolling_averages(df: pd.DataFrame) -> pd.DataFrame:
    """
    Recomputes rolling averages using correct cricket average formula.
    Standard rolling mean underpredicts because it divides by innings
    played rather than dismissals (innings - not_outs).
    """
    df = df.copy()
    fixed_frames = []

    for player_id, player_df in df.groupby("player_id"):
        player_df = player_df.sort_values("career_innings_num").copy()

        batted_mask = player_df["did_not_bat"] == 0
        batted      = player_df[batted_mask].copy()

        for window in [5, 10, 20]:
            col = f"rolling_avg_last_{window}"

            shifted_runs    = batted["runs_clean"].shift(1)
            shifted_not_out = batted["not_out"].shift(1)
            min_p           = max(1, window // 2)

            rolling_runs    = shifted_runs.rolling(
                window, min_periods=min_p
            ).sum()
            rolling_not_out = shifted_not_out.rolling(
                window, min_periods=min_p
            ).sum()
            rolling_inns    = shifted_runs.notna().rolling(
                window, min_periods=min_p
            ).sum()

            rolling_dismissals = (
                rolling_inns - rolling_not_out
            ).clip(lower=1)
            batted[col] = (rolling_runs / rolling_dismissals).round(2)

        # Recompute form delta with corrected rolling avg
        if "career_avg_to_date" in batted.columns:
            batted["form_delta_20_vs_career"] = (
                batted["rolling_avg_last_20"] -
                batted["career_avg_to_date"]
            ).round(2)

        # Merge corrected columns back onto full player df
        for col in ["rolling_avg_last_5", "rolling_avg_last_10",
                    "rolling_avg_last_20", "form_delta_20_vs_career"]:
            if col in batted.columns:
                player_df.loc[batted_mask, col] = batted[col].values

        fixed_frames.append(player_df)

    result = pd.concat(fixed_frames, ignore_index=True)
    print(f"  Rolling averages corrected for "
          f"{df['player_id'].nunique()} players")
    return result