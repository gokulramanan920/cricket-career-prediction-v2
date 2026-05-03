from cricguru import player as cg_player
from cricdata import CricinfoClient
import pandas as pd
import numpy as np
import time

ci = CricinfoClient()

def get_innings(player_id: str, params: dict) -> pd.DataFrame:
    """Fresh Player instance every call — avoids state pollution."""
    p = cg_player.Player(int(player_id))
    try:
        df = p.inn_list(params)
        return df if df is not None and not df.empty else pd.DataFrame()
    except Exception as e:
        print(f"    ERROR in get_innings: {e}")
        return pd.DataFrame()


def get_player_bio(player_id: str) -> dict:
    """
    Pulls DOB, batting hand, bowling style from cricdata.
    Returns dict with keys: dob, bat_hand, bowl_style
    """
    try:
        bio = ci.player_bio(int(player_id))
        dob_str = bio.get("displayDOB", None)
        
        # Parse DOB — format is "DD/MM/YYYY" from cricdata
        dob = pd.to_datetime(dob_str, format="%d/%m/%Y", errors="coerce") \
              if dob_str else pd.NaT
        
        # Batting hand
        bat_styles = bio.get("batStyle", [])
        bat_hand = None
        if bat_styles:
            desc = bat_styles[0].get("shortDescription", "").lower()
            if "lhb" in desc or "left" in desc:
                bat_hand = "LHB"
            elif "rhb" in desc or "right" in desc:
                bat_hand = "RHB"
        
        # Primary bowling style
        bowl_styles = bio.get("bowlStyle", [])
        bowl_style = bowl_styles[0].get("shortDescription", None) \
                     if bowl_styles else None
        
        return {
            "dob":        dob,
            "bat_hand":   bat_hand,
            "bowl_style": bowl_style,
        }
    
    except Exception as e:
        print(f"    ERROR in get_player_bio: {e}")
        return {"dob": pd.NaT, "bat_hand": None, "bowl_style": None}


def clean_runs_column(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    
    runs_raw = df["runs"].astype(str).str.strip()
    
    dnb_mask = runs_raw.isin(["DNB", "TDNB", "-", ""])
    df["did_not_bat"] = dnb_mask.astype(int)
    
    df["not_out"] = (runs_raw.str.contains(r"\*", regex=True) & 
                     ~dnb_mask).astype(int)
    
    df["runs_clean"] = runs_raw.str.replace("*", "", regex=False)
    df["runs_clean"] = pd.to_numeric(df["runs_clean"], errors="coerce")
    df.loc[dnb_mask, "runs_clean"] = np.nan
    
    # Force numeric on all counting columns — cricguru returns these as strings
    for col in ["4s", "6s", "bf", "mins", "sr", "pos"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    
    return df

def compute_match_numbers(df: pd.DataFrame, fmt_class: str) -> pd.DataFrame:
    df = df.copy()
    
    # Get unique match start dates — each unique date = one match
    unique_dates = sorted(df["start_date"].dropna().unique())
    date_to_match_num = {d: i+1 for i, d in enumerate(unique_dates)}
    
    df["match_num"] = df["start_date"].map(date_to_match_num)
    
    # total_matches = number of unique dates, not number of rows
    df["total_matches"] = len(unique_dates)
    
    return df

def compute_age_at_innings(start_date: pd.Series, 
                            dob: pd.Timestamp) -> pd.Series:
    """Computes exact age in decimal years at each innings date."""
    if pd.isna(dob):
        return pd.Series([np.nan] * len(start_date))
    return (start_date - dob).dt.days / 365.25


def compute_expanding_window_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes expanding window features at each innings observation point.
    Features at row N only use rows 1 through N (no leakage).
    
    All features computed with .shift(1) so the current innings
    is never included in its own feature computation.
    """
    df = df.copy()
    df = df.sort_values("career_innings_num").reset_index(drop=True)
    
    # Only use completed innings (not DNB) for average/rate features
    scored = df["runs_clean"].notna()
    
    # ── Expanding career stats (using all innings up to but not including N)
    # shift(1) ensures we never include current innings in features
    df["career_runs_to_date"] = df["runs_clean"].cumsum().shift(1)
    df["career_innings_to_date"] = scored.cumsum().shift(1)
    df["career_not_outs_to_date"] = df["not_out"].cumsum().shift(1)
    
    # Career average = runs / (innings - not outs)
    denom = (df["career_innings_to_date"] - 
             df["career_not_outs_to_date"]).clip(lower=1)
    df["career_avg_to_date"] = (df["career_runs_to_date"] / denom).round(2)
    
    # ── Rolling last N innings (fixed window, shifted) ────────────────────
    for window in [5, 10, 20]:
        col = f"rolling_avg_last_{window}"
        df[col] = (df["runs_clean"]
                   .shift(1)
                   .rolling(window, min_periods=max(1, window // 2))
                   .mean()
                   .round(2))
    
    # ── Delta: recent form vs career baseline ─────────────────────────────
    df["form_delta_20_vs_career"] = (
        df["rolling_avg_last_20"] - df["career_avg_to_date"]
    ).round(2)
    
    # ── Expanding boundary rates ──────────────────────────────────────────
    df["career_fours_to_date"]  = df["4s"].cumsum().shift(1)
    df["career_sixes_to_date"]  = df["6s"].cumsum().shift(1)
    df["career_bf_to_date"]     = pd.to_numeric(
        df["bf"], errors="coerce"
    ).cumsum().shift(1)
    
    df["career_boundary_rate"] = (
        (df["career_fours_to_date"] + df["career_sixes_to_date"]) /
        df["career_bf_to_date"].clip(lower=1)
    ).round(4)
    
    # ── Expanding dot ball / strike rate ─────────────────────────────────
    df["career_sr_to_date"] = (
        df["career_runs_to_date"] / 
        df["career_bf_to_date"].clip(lower=1) * 100
    ).round(2)
    
    # ── Conversion rate (50s to 100s) — expanding ─────────────────────────
    fifties  = ((df["runs_clean"] >= 50) & (df["runs_clean"] < 100))
    hundreds = (df["runs_clean"] >= 100)
    df["career_fifties_to_date"]  = fifties.cumsum().shift(1)
    df["career_hundreds_to_date"] = hundreds.cumsum().shift(1)
    df["conversion_rate"] = (
        df["career_hundreds_to_date"] /
        (df["career_fifties_to_date"] + 
         df["career_hundreds_to_date"]).clip(lower=1)
    ).round(3)
    
    # ── Position stability ────────────────────────────────────────────────
    # Std dev of batting position over last 20 innings — lower = more stable
    df["pos_stability_last_20"] = (
        pd.to_numeric(df["pos"], errors="coerce")
        .shift(1)
        .rolling(20, min_periods=5)
        .std()
        .round(2)
    )
    
    # ── Days since last innings ───────────────────────────────────────────
    df["days_since_last_innings"] = (
        df["start_date"].diff().dt.days
    )
    df["injury_gap_flag"] = (
        df["days_since_last_innings"] > 180
    ).astype(int)
    
    # ── Captain effect: rolling avg as captain ────────────────────────────
    captain_runs = df["runs_clean"].where(df["is_captain"] == 1)
    df["rolling_avg_as_captain_20"] = (
        captain_runs
        .shift(1)
        .rolling(20, min_periods=3)
        .mean()
        .round(2)
    )
    
    return df


def build_full_innings_profile(player_id: str, fmt_class: str,
                                fmt_name: str) -> pd.DataFrame:
    
    print(f"\n  Building profile: player {player_id} — {fmt_name.upper()}")
    base_params = {'class': fmt_class, 'type': 'batting'}
    
    # ── Step 1: Player bio (DOB, handedness) ──────────────────────────────
    print("    Fetching player bio...")
    bio = get_player_bio(player_id)
    print(f"    DOB: {bio['dob']}  Hand: {bio['bat_hand']}")
    time.sleep(0.5)
    
    # ── Step 2: Base innings — keep ALL rows including DNB ─────────────────
    print("    Pulling base innings (all, including DNB)...")
    base_df = get_innings(player_id, {**base_params})
    if base_df.empty:
        print("    No innings found — skipping")
        return pd.DataFrame()
    
    base_df = base_df.copy()
    base_df.columns = ["runs", "mins", "bf", "4s", "6s", "sr",
                        "pos", "dismissal", "inns_num",
                        "opposition", "ground", "start_date"]
    
    # Parse dates before anything else
    base_df["start_date"] = pd.to_datetime(
        base_df["start_date"], format="%d %b %Y", errors="coerce"
    )
    base_df["player_id"] = player_id
    base_df["format"]    = fmt_name
    
    # ── Step 3: Clean runs — flag DNB/TDNB and not-outs ──────────────────
    base_df = clean_runs_column(base_df)
    
    # ── Step 4: Career innings counter (all matches, for display) ─────────
    # matches_played = all rows (includes DNB)
    base_df = compute_match_numbers(base_df, fmt_class)
    
    # career_innings_num = only rows where they actually batted
    base_df["career_innings_num"] = (
        (~base_df["did_not_bat"].astype(bool))
        .cumsum()
    )
    # Set DNB rows to NaN for innings counter
    base_df.loc[base_df["did_not_bat"] == 1, "career_innings_num"] = np.nan
    
    print(f"    Total matches: {base_df['total_matches'].iloc[0]}")
    print(f"    Innings batted: {(base_df['did_not_bat']==0).sum()}")
    print(f"    DNB/TDNB: {base_df['did_not_bat'].sum()}")
    time.sleep(1)
    
    # ── Step 5: Age at each innings ───────────────────────────────────────
    base_df["age_at_innings"] = compute_age_at_innings(
        base_df["start_date"], bio["dob"]
    ).round(2)
    base_df["bat_hand"]   = bio["bat_hand"]
    base_df["bowl_style"] = bio["bowl_style"]
    base_df["dob"]        = bio["dob"]
    
    # ── Step 6: Result flags ──────────────────────────────────────────────
    result_map = {"W": "1", "L": "2", "T": "3", "NR": "5"}
    if fmt_class == "1":
        result_map["D"] = "4"
    
    result_date_sets = {}
    for label, code in result_map.items():
        df = get_innings(player_id, {**base_params, 'result': code})
        result_date_sets[label] = set(
            df["Start Date"].tolist()
        ) if not df.empty else set()
        time.sleep(0.5)
    
    import platform
    if platform.system() == "Windows":
        raw_dates_str = base_df["start_date"].dt.strftime("%#d %b %Y").tolist()
    else:
        raw_dates_str = base_df["start_date"].dt.strftime("%-d %b %Y").tolist()
    
    def map_result(d):
        for label, dates in result_date_sets.items():
            if d in dates: return label
        return "U"
    
    base_df["match_result"] = [map_result(d) for d in raw_dates_str]
    
    # ── Step 7: Home/Away/Neutral ─────────────────────────────────────────
    home_df = get_innings(player_id, {**base_params, 'home_or_away': '1'})
    home_dates = set(home_df["Start Date"].tolist()) \
                 if not home_df.empty else set()
    time.sleep(0.5)
    
    away_df = get_innings(player_id, {**base_params, 'home_or_away': '2'})
    away_dates = set(away_df["Start Date"].tolist()) \
                 if not away_df.empty else set()
    time.sleep(0.5)
    
    def map_venue(d):
        if d in home_dates:  return "home"
        if d in away_dates:  return "away"
        return "neutral"
    
    base_df["venue_type"] = [map_venue(d) for d in raw_dates_str]
    
    # ── Step 8: Captaincy flag ────────────────────────────────────────────
    cap_df = get_innings(player_id, {**base_params, 'captain': '1'})
    cap_dates = set(cap_df["Start Date"].tolist()) \
                if not cap_df.empty else set()
    base_df["is_captain"] = [1 if d in cap_dates else 0 
                              for d in raw_dates_str]
    time.sleep(0.5)
    
    # ── Step 9: Toss winner flag ──────────────────────────────────────────
    toss_df = get_innings(player_id, {**base_params, 'toss': '1'})
    toss_dates = set(toss_df["Start Date"].tolist()) \
                 if not toss_df.empty else set()
    base_df["is_toss_winner"] = [1 if d in toss_dates else 0
                                  for d in raw_dates_str]
    time.sleep(0.5)
    
    # ── Step 10: Tournament type ──────────────────────────────────────────
    tournament_dates = {}
    
    if fmt_class == "2":
        for label, trophy_id in [("WC","12"), ("CH","44"), ("AC","14")]:
            df = get_innings(player_id, {**base_params, 'trophy': trophy_id})
            tournament_dates[label] = set(df["Start Date"].tolist()) \
                                       if not df.empty else set()
            time.sleep(0.5)
    
    elif fmt_class == "3":
        for label, trophy_id in [("WC","89"), ("AC","951")]:
            df = get_innings(player_id, {**base_params, 'trophy': trophy_id})
            tournament_dates[label] = set(df["Start Date"].tolist()) \
                                       if not df.empty else set()
            time.sleep(0.5)
    
    def map_tournament(d):
        for label, dates in tournament_dates.items():
            if d in dates: return label
        return "B"
    
    if fmt_class in ("2", "3"):
        base_df["tournament_type"] = [map_tournament(d) 
                                       for d in raw_dates_str]
    else:
        base_df["tournament_type"] = "series"
    
    # ── Step 11: Expanding window features ───────────────────────────────
    # Only compute on rows where the player actually batted
    batted_df = base_df[base_df["did_not_bat"] == 0].copy()
    batted_df = compute_expanding_window_features(batted_df)
    
    # Merge computed features back onto full df (DNB rows get NaN)
    new_cols = [c for c in batted_df.columns if c not in base_df.columns]
    base_df = base_df.merge(
        batted_df[["career_innings_num"] + new_cols],
        on="career_innings_num",
        how="left"
    )
    
    print(f"    Final shape: {base_df.shape}")
    return base_df


# ── Test on Root and Kohli ────────────────────────────────────────────────

test_cases = [
    ("303669", "1", "test",  "Root"),
    ("253802", "2", "odi",   "Kohli"),
    ("253802", "3", "t20i",  "Kohli"),
]

for player_id, fmt_class, fmt_name, name in test_cases:
    print(f"\n{'='*60}")
    print(f"{name} — {fmt_name.upper()}")
    print("="*60)
    
    profile = build_full_innings_profile(player_id, fmt_class, fmt_name)
    
    if not profile.empty:
        print(f"\nColumns: {list(profile.columns)}")
        print(f"\nSample (first 5 batted innings):")
        batted = profile[profile["did_not_bat"] == 0].head(5)
        print(batted[["start_date", "runs_clean", "not_out",
                       "age_at_innings", "bat_hand",
                       "career_avg_to_date", "rolling_avg_last_20",
                       "match_result", "venue_type",
                       "is_captain", "tournament_type"]].to_string())
        
        print(f"\nStats:")
        print(f"  Total matches:    {len(profile)}")
        print(f"  Innings batted:   {(profile['did_not_bat']==0).sum()}")
        print(f"  DNB/TDNB:         {(profile['did_not_bat']==1).sum()}")
        print(f"  Not outs:         {profile['not_out'].sum()}")
        print(f"  DOB:              {profile['dob'].iloc[0]}")
        print(f"  Bat hand:         {profile['bat_hand'].iloc[0]}")
        print(f"  Captain innings:  {profile['is_captain'].sum()}")
        if "tournament_type" in profile.columns:
            print(f"\nTournament breakdown:")
            print(profile["tournament_type"].value_counts().to_string())
        
        profile.to_csv(
            f"{name.lower()}_{fmt_name}_complete_profile.csv", index=False
        )
        print(f"\nSaved {name.lower()}_{fmt_name}_complete_profile.csv")
    
    time.sleep(3)