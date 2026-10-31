# tests/test_opposition_strength.py
# Leakage tests for the date-ordered opposition strength pass.
# Run: python tests/test_opposition_strength.py   (or pytest, once installed)
import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from data_pipeline.config_venues import encode_match_country
from data_pipeline.opposition_strength import add_opposition_and_era_features

OUTPUT_COLS = [
    "era_avg", "era_rpi", "era_sr", "batter_skill_avg", "batter_dismissal_prob", "cond_factor",
    "opp_strength_avg", "opp_strength", "opp_strength_overall",
    "opp_sample_dismissals", "expected_runs", "adj_runs",
]


def _load_raw(fmt: str) -> pd.DataFrame:
    path = os.path.join(PROJECT_ROOT, f"data/innings_profiles/all_players_{fmt}.csv")
    df = pd.read_csv(path, dtype={"player_id": str, "inns_num": str}, low_memory=False)
    df["start_date"] = pd.to_datetime(df["start_date"], errors="coerce")
    return encode_match_country(df)


def _assert_same(full: pd.DataFrame, part: pd.DataFrame, label: str):
    for col in OUTPUT_COLS:
        a = full.loc[part.index, col].to_numpy(float)
        b = part[col].to_numpy(float)
        assert np.allclose(a, b, equal_nan=True, rtol=1e-9, atol=1e-9), (
            f"{label}: {col} differs on {np.sum(~np.isclose(a, b, equal_nan=True))} rows"
        )


def test_truncation_matches_full_run():
    """Values up to date t must be identical whether or not later data exists."""
    for fmt in ["test", "odi", "t20i"]:
        raw = _load_raw(fmt)
        full = add_opposition_and_era_features(raw, fmt)
        dates = raw["start_date"].dropna().sort_values()

        for q in [0.3, 0.6, 0.9]:
            cutoff = dates.quantile(q)
            part = add_opposition_and_era_features(raw[raw["start_date"] <= cutoff], fmt)
            _assert_same(full, part, f"{fmt} cutoff {cutoff.date()}")

            # The specific check: one player's adjusted runs up to the cutoff
            batted = part[part["did_not_bat"] == 0]
            pid = batted["player_id"].value_counts().index[0]
            rows = batted[batted["player_id"] == pid].index
            assert np.allclose(full.loc[rows, "adj_runs"], part.loc[rows, "adj_runs"],
                               equal_nan=True), (
                f"{fmt}: adj_runs for player {pid} changed when future data was added"
            )
        print(f"  {fmt}: truncation test passed at 3 cutoffs")


def test_same_day_innings_do_not_see_each_other():
    """Row order within a date must not matter — no innings reads its own day."""
    raw = _load_raw("odi")
    shuffled = raw.sample(frac=1.0, random_state=0)
    a = add_opposition_and_era_features(raw, "odi")
    b = add_opposition_and_era_features(shuffled, "odi").loc[raw.index]
    _assert_same(a, b, "shuffled row order")
    print("  odi: row-order test passed")


if __name__ == "__main__":
    test_truncation_matches_full_run()
    test_same_day_innings_do_not_see_each_other()
    print("All opposition strength leakage tests passed ✓")
