import pandas as pd
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exploratory_data_analysis.data_prep import load_enriched

df = load_enriched("test")

# Split into categories for easier review
print("=== ALL COLUMNS IN DATASET ===\n")

print("── Identifiers ──")
id_cols = ["player_id", "player_name", "country", "country_code", 
           "format", "dob", "start_date", "match_num", "total_matches"]
for c in id_cols:
    if c in df.columns:
        print(f"  {c}: {df[c].dtype} | sample: {df[c].iloc[10]}")

print("\n── Raw innings stats ──")
raw_cols = ["runs", "runs_clean", "mins", "bf", "4s", "6s", 
            "sr", "pos", "dismissal", "inns_num"]
for c in raw_cols:
    if c in df.columns:
        print(f"  {c}: {df[c].dtype} | nulls: {df[c].isna().sum()}")

print("\n── Match context flags ──")
context_cols = ["match_result", "venue_type", "is_captain", 
                "is_toss_winner", "tournament_type",
                "match_country", "opposition", "opposition_tier",
                "ground"]
for c in context_cols:
    if c in df.columns:
        print(f"  {c}: {df[c].dtype} | unique: {df[c].nunique()} | "
              f"sample: {df[c].value_counts().index[0]}")

print("\n── Player bio features ──")
bio_cols = ["bat_hand", "bowl_style", "age_at_innings", 
            "avg_batting_position"]
for c in bio_cols:
    if c in df.columns:
        print(f"  {c}: {df[c].dtype} | nulls: {df[c].isna().sum()}")

print("\n── Expanding window features ──")
expanding_cols = [c for c in df.columns if any(x in c for x in [
    "career_", "conversion_rate", "pos_stability"
])]
for c in sorted(expanding_cols):
    if c in df.columns:
        print(f"  {c}: {df[c].dtype} | nulls: {df[c].isna().sum()}")

print("\n── Rolling form features ──")
rolling_cols = [c for c in df.columns if "rolling" in c or "form_delta" in c]
for c in sorted(rolling_cols):
    if c in df.columns:
        print(f"  {c}: {df[c].dtype} | nulls: {df[c].isna().sum()}")

print("\n── Layoff / injury flags ──")
flag_cols = [c for c in df.columns if "flag" in c or "layoff" in c 
             or "injury" in c]
for c in flag_cols:
    if c in df.columns:
        print(f"  {c}: {df[c].dtype} | sum: {df[c].sum()}")

print("\n── Derived time features ──")
time_cols = ["match_year", "decade", "era_5yr", 
             "career_innings_num", "did_not_bat", "not_out"]
for c in time_cols:
    if c in df.columns:
        print(f"  {c}: {df[c].dtype} | nulls: {df[c].isna().sum()}")

print("\n── Model use ──")
if "model_use" in df.columns:
    print(f"  model_use: {df['model_use'].value_counts().to_dict()}")

print(f"\nTotal columns: {len(df.columns)}")
print(f"\nAll column names:")
print(sorted(df.columns.tolist()))