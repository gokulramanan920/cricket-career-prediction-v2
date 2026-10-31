# scrape_utils.py
from cricguru import player as cg_player
from cricdata import CricinfoClient
import pandas as pd
import numpy as np
import time
import platform
from config import DNB_MARKERS

ci = CricinfoClient()


# ── Core data fetching ────────────────────────────────────────────────────

def get_innings(player_id: str, params: dict) -> pd.DataFrame:
    """
    Fresh Player instance every call — avoids cricguru state pollution.
    Returns empty DataFrame if no data found or error occurs.
    """
    p = cg_player.Player(int(player_id))
    try:
        df = p.inn_list(params)
        return df if df is not None and not df.empty else pd.DataFrame()
    except Exception as e:
        print(f"    ERROR in get_innings (player {player_id}): {e}")
        return pd.DataFrame()


def get_player_bio(player_id: str) -> dict:
    """
    Pulls DOB, batting hand, bowling style from cricdata.
    Returns dict with keys: dob, bat_hand, bowl_style.
    Falls back to NaN/None gracefully if cricdata fails.
    """
    try:
        bio = ci.player_bio(int(player_id))
        dob_str = bio.get("displayDOB", None)

        dob = pd.to_datetime(dob_str, format="%d/%m/%Y", errors="coerce") \
              if dob_str else pd.NaT

        bat_styles = bio.get("batStyle", [])
        bat_hand = None
        if bat_styles:
            desc = bat_styles[0].get("shortDescription", "").lower()
            if "lhb" in desc or "left" in desc:
                bat_hand = "LHB"
            elif "rhb" in desc or "right" in desc:
                bat_hand = "RHB"

        bowl_styles = bio.get("bowlStyle", [])
        bowl_style = bowl_styles[0].get("shortDescription", None) \
                     if bowl_styles else None

        return {
            "dob":        dob,
            "bat_hand":   bat_hand,
            "bowl_style": bowl_style,
        }

    except Exception as e:
        print(f"    ERROR in get_player_bio (player {player_id}): {e}")
        return {
            "dob":          pd.NaT,
            "bat_hand":     None,
            "bowl_style":   None,
        }


# ── Data cleaning ─────────────────────────────────────────────────────────

def clean_runs_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handles all run value edge cases from cricguru:
      DNB_MARKERS (DNB / TDNB / - / '' / absent / sub)
                            → did_not_bat = 1, runs_clean = NaN
      100*                  → not_out = 1,     runs_clean = 100
      0                     → not_out = 0,     runs_clean = 0

    Also forces all counting columns (4s, 6s, bf, mins, sr, pos)
    to numeric since cricguru returns them as strings.
    """
    df = df.copy()

    runs_raw = df["runs"].astype(str).str.strip()

    # Did not bat flag
    dnb_mask = runs_raw.isin(DNB_MARKERS)
    df["did_not_bat"] = dnb_mask.astype(int)

    # Not out flag — any value containing * that isn't DNB
    df["not_out"] = (
        runs_raw.str.contains(r"\*", regex=True) & ~dnb_mask
    ).astype(int)

    # Clean numeric runs — strip * and convert
    df["runs_clean"] = runs_raw.str.replace("*", "", regex=False)
    df["runs_clean"] = pd.to_numeric(df["runs_clean"], errors="coerce")
    df.loc[dnb_mask, "runs_clean"] = np.nan

    # Force numeric on all counting columns
    for col in ["4s", "6s", "bf", "mins", "sr", "pos"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def get_raw_date_strings(start_date_series: pd.Series) -> list:
    """
    Formats datetime series to match cricguru's date string format.
    Cricguru returns dates without leading zeros: "9 Jan 2011" not "09 Jan 2011".
    Uses platform-appropriate strftime flag.
    """
    if platform.system() == "Windows":
        return start_date_series.dt.strftime("%#d %b %Y").tolist()
    else:
        return start_date_series.dt.strftime("%-d %b %Y").tolist()


# ── Match and innings numbering ───────────────────────────────────────────

def compute_match_numbers(df: pd.DataFrame, fmt_class: str) -> pd.DataFrame:
    """
    Computes match number by grouping on start_date.

    For Tests: same match start date appears for both innings of a match.
    For ODIs/T20Is: one match per date.
    Statsguru always uses the match start date for all innings of that match
    so grouping by start_date correctly identifies unique matches.
    """
    df = df.copy()

    unique_dates = sorted(df["start_date"].dropna().unique())
    date_to_match_num = {d: i + 1 for i, d in enumerate(unique_dates)}

    df["match_num"]      = df["start_date"].map(date_to_match_num)
    df["total_matches"]  = len(unique_dates)

    return df


# ── Age computation ───────────────────────────────────────────────────────

def compute_age_at_innings(start_date: pd.Series,
                            dob: pd.Timestamp) -> pd.Series:
    """Computes exact age in decimal years at each innings date."""
    if pd.isna(dob):
        return pd.Series([np.nan] * len(start_date), index=start_date.index)
    return (start_date - dob).dt.days / 365.25


# ── Expanding window feature engineering ─────────────────────────────────

def compute_expanding_window_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes expanding window features at each innings observation point.
    All features use .shift(1) so the current innings never contributes
    to its own feature vector — strict temporal leakage prevention.

    Input df should contain only batted innings (did_not_bat == 0),
    sorted by career_innings_num ascending.
    """
    df = df.copy()
    df = df.sort_values("career_innings_num").reset_index(drop=True)

    scored = df["runs_clean"].notna()

    # ── Expanding career stats ────────────────────────────────────────────
    df["career_runs_to_date"]     = df["runs_clean"].cumsum().shift(1)
    df["career_innings_to_date"]  = scored.cumsum().shift(1)
    df["career_not_outs_to_date"] = df["not_out"].cumsum().shift(1)

    denom = (
        df["career_innings_to_date"] - df["career_not_outs_to_date"]
    ).clip(lower=1)
    df["career_avg_to_date"] = (
        df["career_runs_to_date"] / denom
    ).round(2)

    # ── Rolling averages — last 5, 10, 20 innings ─────────────────────────
    for window in [5, 10, 20]:
        df[f"rolling_avg_last_{window}"] = (
            df["runs_clean"]
            .shift(1)
            .rolling(window, min_periods=max(1, window // 2))
            .mean()
            .round(2)
        )

    # ── Form delta: recent form vs career baseline ────────────────────────
    df["form_delta_20_vs_career"] = (
        df["rolling_avg_last_20"] - df["career_avg_to_date"]
    ).round(2)

    # ── Expanding boundary stats ──────────────────────────────────────────
    df["career_fours_to_date"]  = df["4s"].cumsum().shift(1)
    df["career_sixes_to_date"]  = df["6s"].cumsum().shift(1)
    df["career_bf_to_date"]     = (
        pd.to_numeric(df["bf"], errors="coerce").cumsum().shift(1)
    )

    df["career_boundary_rate"] = (
        (df["career_fours_to_date"] + df["career_sixes_to_date"]) /
        df["career_bf_to_date"].clip(lower=1)
    ).round(4)

    # ── Expanding strike rate ─────────────────────────────────────────────
    df["career_sr_to_date"] = (
        df["career_runs_to_date"] /
        df["career_bf_to_date"].clip(lower=1) * 100
    ).round(2)

    # ── Conversion rate (50s to 100s) — expanding ────────────────────────
    fifties  = (df["runs_clean"] >= 50) & (df["runs_clean"] < 100)
    hundreds = df["runs_clean"] >= 100
    df["career_fifties_to_date"]  = fifties.cumsum().shift(1)
    df["career_hundreds_to_date"] = hundreds.cumsum().shift(1)
    df["conversion_rate"] = (
        df["career_hundreds_to_date"] /
        (df["career_fifties_to_date"] +
         df["career_hundreds_to_date"]).clip(lower=1)
    ).round(3)

    # ── Position stability — std dev over last 20 innings ────────────────
    df["pos_stability_last_20"] = (
        pd.to_numeric(df["pos"], errors="coerce")
        .shift(1)
        .rolling(20, min_periods=5)
        .std()
        .round(2)
    )

    # ── Days since last innings + injury gap flag ─────────────────────────
    df["days_since_last_innings"] = df["start_date"].diff().dt.days
    df["layoff_flag"] = (
        df["days_since_last_innings"] > 365
    ).astype(int)

    # ── Rolling avg as captain ────────────────────────────────────────────
    captain_runs = df["runs_clean"].where(df["is_captain"] == 1)
    df["rolling_avg_as_captain_20"] = (
        captain_runs
        .shift(1)
        .rolling(20, min_periods=3)
        .mean()
        .round(2)
    )

    return df


# ── Main profile builder ──────────────────────────────────────────────────

def build_full_innings_profile(player_id: str,
                                fmt_class: str,
                                fmt_name: str) -> pd.DataFrame:
    """
    Builds a complete innings-level profile for one player in one format.

    Pulls base innings + all contextual flag sets (result, venue,
    captain, toss, tournament), cleans data, computes match numbers,
    computes age at each innings, and runs expanding window feature
    engineering on batted innings only.

    DNB/TDNB rows are retained with did_not_bat=1 for correct
    match count display on the frontend.

    Returns empty DataFrame if no innings data found.
    """
    print(f"\n    Building profile: player {player_id} — {fmt_name.upper()}")
    base_params = {'class': fmt_class, 'type': 'batting'}

    # ── Step 1: Player bio ────────────────────────────────────────────────
    print("      Fetching player bio...")
    bio = get_player_bio(player_id)
    print(f"      DOB: {bio['dob']}  Hand: {bio['bat_hand']}")
    time.sleep(0.5)

    # ── Step 2: Base innings — keep ALL rows including DNB ────────────────
    print("      Pulling base innings...")
    base_df = get_innings(player_id, {**base_params})

    if base_df.empty:
        print("      No innings found — skipping")
        return pd.DataFrame()

    base_df = base_df.copy()
    base_df.columns = [
        "runs", "mins", "bf", "4s", "6s", "sr",
        "pos", "dismissal", "inns_num",
        "opposition", "ground", "start_date"
    ]

    # Parse dates immediately
    base_df["start_date"] = pd.to_datetime(
        base_df["start_date"], format="%d %b %Y", errors="coerce"
    )
    base_df["player_id"] = player_id
    base_df["format"]    = fmt_name

    # ── Step 3: Clean runs and force numeric columns ──────────────────────
    base_df = clean_runs_column(base_df)

    # ── Step 4: Match numbers and career innings counter ──────────────────
    base_df = compute_match_numbers(base_df, fmt_class)

    base_df["career_innings_num"] = (
        (~base_df["did_not_bat"].astype(bool)).cumsum()
    )
    base_df.loc[
        base_df["did_not_bat"] == 1, "career_innings_num"
    ] = np.nan

    print(f"      Matches: {base_df['total_matches'].iloc[0]} | "
          f"Innings: {(base_df['did_not_bat']==0).sum()} | "
          f"DNB: {base_df['did_not_bat'].sum()}")
    time.sleep(1)

    # ── Step 5: Bio features ──────────────────────────────────────────────
    base_df["age_at_innings"] = compute_age_at_innings(
        base_df["start_date"], bio["dob"]
    ).round(2)
    base_df["bat_hand"]   = bio["bat_hand"]
    base_df["bowl_style"] = bio["bowl_style"]
    base_df["dob"]        = bio["dob"]

    # ── Step 6: Date strings for flag matching ────────────────────────────
    raw_dates_str = get_raw_date_strings(base_df["start_date"])

    # ── Step 7: Match result flags ────────────────────────────────────────
    result_map = {"W": "1", "L": "2", "T": "3", "NR": "5"}
    if fmt_class == "1":
        result_map["D"] = "4"

    result_date_sets = {}
    for label, code in result_map.items():
        flag_df = get_innings(player_id, {**base_params, 'result': code})
        result_date_sets[label] = (
            set(flag_df["Start Date"].tolist()) if not flag_df.empty else set()
        )
        time.sleep(0.5)

    def map_result(d):
        for label, dates in result_date_sets.items():
            if d in dates:
                return label
        return "U"

    base_df["match_result"] = [map_result(d) for d in raw_dates_str]

    # ── Step 8: Home / Away / Neutral ─────────────────────────────────────
    home_df = get_innings(player_id, {**base_params, 'home_or_away': '1'})
    home_dates = (
        set(home_df["Start Date"].tolist()) if not home_df.empty else set()
    )
    time.sleep(0.5)

    away_df = get_innings(player_id, {**base_params, 'home_or_away': '2'})
    away_dates = (
        set(away_df["Start Date"].tolist()) if not away_df.empty else set()
    )
    time.sleep(0.5)

    def map_venue(d):
        if d in home_dates:  return "home"
        if d in away_dates:  return "away"
        return "neutral"

    base_df["venue_type"] = [map_venue(d) for d in raw_dates_str]

    # ── Step 9: Captaincy flag ────────────────────────────────────────────
    cap_df = get_innings(player_id, {**base_params, 'captain': '1'})
    cap_dates = (
        set(cap_df["Start Date"].tolist()) if not cap_df.empty else set()
    )
    base_df["is_captain"] = [
        1 if d in cap_dates else 0 for d in raw_dates_str
    ]
    time.sleep(0.5)

    # ── Step 10: Toss winner flag ──────────────────────────────────────────
    toss_df = get_innings(player_id, {**base_params, 'toss': '1'})
    toss_dates = (
        set(toss_df["Start Date"].tolist()) if not toss_df.empty else set()
    )
    base_df["is_toss_winner"] = [
        1 if d in toss_dates else 0 for d in raw_dates_str
    ]
    time.sleep(0.5)

    # ── Step 11: Tournament type ───────────────────────────────────────────
    tournament_dates = {}

    if fmt_class == "2":  # ODI
        for label, trophy_id in [("WC", "12"), ("CH", "44"), ("AC", "14")]:
            flag_df = get_innings(
                player_id, {**base_params, 'trophy': trophy_id}
            )
            tournament_dates[label] = (
                set(flag_df["Start Date"].tolist()) if not flag_df.empty else set()
            )
            time.sleep(0.5)

    elif fmt_class == "3":  # T20I
        for label, trophy_id in [("WC", "89"), ("AC", "951")]:
            flag_df = get_innings(
                player_id, {**base_params, 'trophy': trophy_id}
            )
            tournament_dates[label] = (
                set(flag_df["Start Date"].tolist()) if not flag_df.empty else set()
            )
            time.sleep(0.5)

    def map_tournament(d):
        for label, dates in tournament_dates.items():
            if d in dates:
                return label
        return "B"

    if fmt_class in ("2", "3"):
        base_df["tournament_type"] = [
            map_tournament(d) for d in raw_dates_str
        ]
    else:
        base_df["tournament_type"] = "series"

    # ── Step 12: Expanding window features ────────────────────────────────
    # Compute on batted innings only — DNB rows get NaN via left merge
    batted_df = base_df[base_df["did_not_bat"] == 0].copy()
    batted_df = compute_expanding_window_features(batted_df)

    new_cols = [c for c in batted_df.columns if c not in base_df.columns]

    base_df = base_df.merge(
        batted_df[["career_innings_num"] + new_cols],
        on="career_innings_num",
        how="left"
    )

    print(f"      Final shape: {base_df.shape}")
    return base_df