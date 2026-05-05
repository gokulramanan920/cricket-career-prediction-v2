# 02_bulk_innings_pull.py
import pandas as pd
import numpy as np
import time
import os
import sys
from pathlib import Path
from config import FORMAT_THRESHOLDS
from scrape_utils import (
    get_innings,
    get_player_bio,
    clean_runs_column,
    compute_match_numbers,
    compute_age_at_innings,
    compute_expanding_window_features,
    build_full_innings_profile,
    get_raw_date_strings
)

# Ensure script always runs relative to project root
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)
sys.path.insert(0, project_root)


# ── CSV helpers ───────────────────────────────────────────────────────────

def get_already_scraped_ids(fmt_name: str,
                             output_dir: str) -> set:
    """
    Returns set of player_ids already present in the consolidated CSV.
    Reads only the player_id column for efficiency.
    """
    output_path = f"{output_dir}/all_players_{fmt_name}.csv"
    if not os.path.exists(output_path):
        return set()
    try:
        existing = pd.read_csv(
            output_path,
            usecols=["player_id"],
            dtype={"player_id": str}
        )
        return set(existing["player_id"].unique())
    except Exception:
        return set()


def append_to_format_csv(profile: pd.DataFrame,
                          fmt_name: str,
                          output_dir: str):
    """
    Appends player innings to consolidated format CSV.
    Creates file with header if it doesn't exist.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    output_path = f"{output_dir}/all_players_{fmt_name}.csv"

    if os.path.exists(output_path):
        profile.to_csv(output_path, mode="a", header=False, index=False)
    else:
        profile.to_csv(output_path, mode="w", header=True, index=False)


def remove_player_from_csv(player_id: str,
                            fmt_name: str,
                            output_dir: str):
    """
    Removes all rows for a specific player from the consolidated CSV.
    Used when re-scraping a player to avoid duplicate rows.
    """
    output_path = f"{output_dir}/all_players_{fmt_name}.csv"
    if not os.path.exists(output_path):
        return

    df = pd.read_csv(output_path, dtype={"player_id": str})
    before = len(df)
    df = df[df["player_id"] != str(player_id)]
    after = len(df)

    df.to_csv(output_path, index=False)
    if before != after:
        print(f"      Cache: removed {before - after} stale rows "
              f"for player {player_id} from {fmt_name} CSV")


def clear_format_csv(fmt_name: str, output_dir: str):
    """
    Deletes a consolidated format CSV entirely.
    Used in test mode to start fresh.
    """
    output_path = f"{output_dir}/all_players_{fmt_name}.csv"
    if os.path.exists(output_path):
        os.remove(output_path)
        print(f"  Cleared {output_path}")


# ── Player name lookup ────────────────────────────────────────────────────

def get_player_display_name(player_row: pd.Series) -> str:
    """
    Extracts clean display name from player_name column.
    Statsguru format: "JE Root (ENG)" → "JE Root"
    Falls back to player_id if name unavailable.
    """
    raw = str(player_row.get("player_name", ""))
    # Strip country code in parentheses
    name = raw.split("(")[0].strip()
    return name if name else str(player_row["player_id"])


# ── Core pull logic ───────────────────────────────────────────────────────

def get_format_model_use(player_row: pd.Series, fmt_name: str) -> int:
    """
    Returns 1 if player meets projection threshold for this format.
    Returns 0 if tracked but doesn't meet threshold.
    """
    return 1 if player_row.get(f"qualifies_{fmt_name}", False) else 0


def pull_all_formats_for_player(player_row: pd.Series,
                                 output_dir: str,
                                 skip_existing: bool = True,
                                 force_rescrape: bool = False):
    """
    Pulls all three formats for a single player in one pass.
    
    skip_existing=True  → skip formats already in consolidated CSV
    force_rescrape=True → remove stale rows and re-pull regardless
    """
    player_id    = str(player_row["player_id"])
    player_name  = get_player_display_name(player_row)

    country      = player_row.get("country", None)
    country_code = player_row.get("country_code", None)

    print(f"\n  {player_name} ({player_id})")
    print(f"{country_code} | "    
          f"Test:  {'PROJECTABLE' if get_format_model_use(player_row, 'test')  else 'TRACKING'} | "
          f"ODI:   {'PROJECTABLE' if get_format_model_use(player_row, 'odi')   else 'TRACKING'} | "
          f"T20I:  {'PROJECTABLE' if get_format_model_use(player_row, 't20i')  else 'TRACKING'}")

    for fmt_class, config in FORMAT_THRESHOLDS.items():
        fmt_name  = config["name"]
        model_use = get_format_model_use(player_row, fmt_name)

        # ── Cache logic ───────────────────────────────────────────────
        already_scraped = player_id in get_already_scraped_ids(
            fmt_name, output_dir
        )

        if already_scraped:
            if force_rescrape:
                # Remove stale rows before re-pulling
                remove_player_from_csv(player_id, fmt_name, output_dir)
            elif skip_existing:
                print(f"    {fmt_name.upper():5s}: cached — skipping")
                continue

        # ── Pull ──────────────────────────────────────────────────────
        try:
            profile = build_full_innings_profile(
                player_id, fmt_class, fmt_name
            )

            # Defensive: no data for this format
            if profile is None or profile.empty:
                print(f"    {fmt_name.upper():5s}: no data found — skipping")
                time.sleep(1)
                continue

            # Add player name and model_use flag
            profile["player_name"] = player_name
            profile["model_use"]   = model_use
            profile["country"]      = country
            profile["country_code"] = country_code

            # Soft validation warning
            innings_batted = (profile["did_not_bat"] == 0).sum()
            min_innings    = config["min_innings"]
            if model_use == 1 and innings_batted < min_innings:
                print(f"    WARNING: {fmt_name.upper()} model_use=1 but "
                      f"only {innings_batted} innings scraped "
                      f"(threshold: {min_innings}) — check data")

            append_to_format_csv(profile, fmt_name, output_dir)

            total_matches = profile["total_matches"].iloc[0]
            print(f"    {fmt_name.upper():5s}: {total_matches} matches, "
                  f"{innings_batted} innings | "
                  f"model_use={model_use} "
                  f"({'PROJECTABLE' if model_use else 'TRACKING'}) — appended")

        except Exception as e:
            print(f"    {fmt_name.upper():5s}: ERROR — {e} — skipping")

        time.sleep(1.5)


# ── Main entry point ──────────────────────────────────────────────────────

def run_bulk_pull(output_dir: str = "data/innings_profiles",
                  skip_existing: bool = True,
                  force_rescrape: bool = False,
                  test_mode: bool = False,
                  test_player_ids: list = None):
    """
    Main bulk pull entry point.

    skip_existing=True   → skip players already in consolidated CSV (default)
    force_rescrape=True  → remove stale rows and re-pull for all players
    test_mode=True       → run on test_player_ids only, clears test CSVs first
    """

    # ── Load master pool ──────────────────────────────────────────────
    master_path = "data_pipeline/data/qualifying_ids/master_player_pool.csv"

    if test_mode and test_player_ids:
        # In test mode, clear existing test CSVs for a fresh run
        print("TEST MODE: clearing existing test profile CSVs...")
        for config in FORMAT_THRESHOLDS.values():
            clear_format_csv(config["name"], output_dir)

        # Build test player rows
        if os.path.exists(master_path):
            master_df = pd.read_csv(master_path, dtype={"player_id": str})
            master_df = master_df[
                master_df["player_id"].isin(
                    [str(p) for p in test_player_ids]
                )
            ].copy()

            # If any test IDs aren't in master pool yet, add manually
            found_ids  = set(master_df["player_id"].tolist())
            missing    = [str(p) for p in test_player_ids
                          if str(p) not in found_ids]
            if missing:
                print(f"  IDs not in master pool, using defaults: {missing}")
        else:
            master_df = pd.DataFrame()

        # Fallback manual rows for Jaiswal and Holder
        if len(master_df) < len(test_player_ids):
            master_df = pd.DataFrame([
                {
                    "player_id":       "1151278",
                    "player_name":     "YBK Jaiswal (IND)",
                    "country":         "India",
                    "country_code":    "IND",
                    "qualifies_test":  True,
                    "qualifies_odi":   False,
                    "qualifies_t20i":  False,
                },
                {
                    "player_id":       "391485",
                    "player_name":     "JO Holder (WI)",
                    "country":         "West Indies",
                    "country_code":    "WI",
                    "qualifies_test":  True,
                    "qualifies_odi":   True,
                    "qualifies_t20i":  False,
                },
            ])

        print(f"TEST MODE: {len(master_df)} players")
        # In test mode always force rescrape for clean output
        force_rescrape = True

    else:
        if not os.path.exists(master_path):
            raise FileNotFoundError(
                "master_player_pool.csv not found. "
                "Run 01_get_qualifying_ids.py first."
            )
        master_df = pd.read_csv(master_path, dtype={"player_id": str})
        print(f"FULL RUN: {len(master_df)} players from master pool")

    # ── Progress summary ──────────────────────────────────────────────
    total = len(master_df)
    failed = []

    for i, (_, player_row) in enumerate(master_df.iterrows()):
        print(f"\nProgress: {i+1}/{total}")
        try:
            pull_all_formats_for_player(
                player_row,
                output_dir=output_dir,
                skip_existing=skip_existing,
                force_rescrape=force_rescrape
            )
        except Exception as e:
            pid = str(player_row["player_id"])
            print(f"  FAILED for player {pid}: {e}")
            failed.append(pid)

        time.sleep(3)

    if failed:
        pd.DataFrame({"player_id": failed}).to_csv(
            "data/failed_players.csv", index=False
        )
        print(f"\n{len(failed)} players failed — "
              f"saved to data/failed_players.csv")

    print(f"\nBulk pull complete. Output: {output_dir}/")


# ── Run ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_bulk_pull(
        output_dir="data/innings_profiles",
        skip_existing=True,
        force_rescrape=False,
        test_mode=False,
    )