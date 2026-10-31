# 00_data_prep.py
import pandas as pd
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_pipeline.config_venues import encode_match_country
from data_pipeline.opposition_strength import add_opposition_and_era_features
from data_pipeline.config import DNB_MARKERS
from legacy.config_opposition import encode_opposition_tier_column
from legacy.feature_fixes import fix_rolling_averages


def mark_absent_innings_as_dnb(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies the DNB markers from scrape_utils to already-scraped data:
    marker rows become did_not_bat = 1 with no runs and no innings number.
    """
    df = df.copy()
    is_marker = df["runs"].astype(str).str.strip().isin(DNB_MARKERS)
    df.loc[is_marker, "did_not_bat"] = 1
    df.loc[is_marker, ["runs_clean", "not_out"]] = [np.nan, 0]
    df.loc[is_marker, "career_innings_num"] = np.nan
    return df


def load_enriched(fmt_name: str,
                  base_dir: str = "data/innings_profiles") -> pd.DataFrame:

    path = f"{base_dir}/all_players_{fmt_name}.csv"
    
    # low_memory=False prevents DtypeWarning on mixed type columns
    # inns_num has mixed types (int + string 'DNB') — handled below
    df = pd.read_csv(
        path,
        dtype={"player_id": str, "inns_num": str},
        low_memory=False
    )

    # ── Parse dates ───────────────────────────────────────────────────────
    df["start_date"] = pd.to_datetime(df["start_date"], errors="coerce")

    # Null check
    null_dates = df["start_date"].isna().sum()
    if null_dates > 0:
        print(f"  WARNING: {null_dates} null start_date values in "
              f"{fmt_name.upper()}")

    # Extract year — list comprehension avoids Series dtype ambiguity
    df["match_year"] = [
        d.year if pd.notna(d) else None
        for d in df["start_date"]
    ]

    # ── Absent / substituted innings are not batted innings ───────────────
    # Scraped before scrape_utils.clean_runs_column learned these markers,
    # so they arrive as did_not_bat = 0 with no runs
    df = mark_absent_innings_as_dnb(df)

    # ── Apply venue country encoding ──────────────────────────────────────
    df = encode_match_country(df)

    # ── Legacy hand-coded opposition tier (legacy/ training rows only) ────
    df = encode_opposition_tier_column(df, fmt_name)

    # ── Data-driven opposition strength + era baselines ───────────────────
    df = add_opposition_and_era_features(df, fmt_name)

    # ── Corrected rolling averages (cricket formula: runs / dismissals) ───
    df = fix_rolling_averages(df)

    # ── Derived time features ─────────────────────────────────────────────
    df["decade"] = (df["match_year"] // 10 * 10)
    df["era_5yr"] = (
        (df["match_year"] // 5 * 5).astype("Int64").astype(str) + "-" +
        ((df["match_year"] // 5 * 5) + 4).astype("Int64").astype(str)
    )

    # ── Average batting position per player (expanding, leakage-free) ─────
    # shift(1) so each innings only sees positions from earlier innings,
    # matching the other expanding features from the bulk pull
    batted_mask = df["did_not_bat"] == 0
    batted = df[batted_mask].sort_values(["player_id", "career_innings_num"])
    df.loc[batted.index, "avg_batting_position"] = (
        batted.groupby("player_id")["pos"]
        .transform(lambda s: s.shift(1).expanding().mean())
        .round(2)
    )

    return df


if __name__ == "__main__":
    for fmt in ["test", "odi", "t20i"]:
        print(f"\n{'='*50}")
        print(f"FORMAT: {fmt.upper()}")
        print(f"{'='*50}")

        df = load_enriched(fmt)

        # ── Null start_date audit ─────────────────────────────────────────
        null_dates = df["start_date"].isna().sum()
        total_rows = len(df)
        print(f"\nstart_date null check:")
        print(f"  Total rows:       {total_rows}")
        print(f"  Null start_dates: {null_dates}")
        if null_dates > 0:
            print(f"  Null rate:        {null_dates/total_rows:.2%}")
            print(f"  Sample null rows:")
            print(df[df["start_date"].isna()][
                ["player_id", "player_name", "runs", "opposition", "ground"]
            ].head(10).to_string())
        else:
            print(f"  ✓ No null start_dates — date parsing clean")

        # ── General shape summary ─────────────────────────────────────────
        print(f"\nDataset summary:")
        print(f"  Rows:             {total_rows}")
        print(f"  Unique players:   {df['player_id'].nunique()}")
        print(f"  Date range:       {df['start_date'].min().date()} → "
              f"{df['start_date'].max().date()}")

        print(f"\nOpposition tier distribution:")
        print(f"  {df['opposition_tier'].value_counts().to_dict()}")

        print(f"\nMatch country top 5:")
        print(f"  {df['match_country'].value_counts().head(5).to_dict()}")