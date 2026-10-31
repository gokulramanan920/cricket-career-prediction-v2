# data_pipeline/opposition_strength.py
# Data-driven opposition strength, batting conditions and era baselines.
# Replaces the hand-encoded tiers in config_opposition.py (kept for comparison).
#
# Model (per format):
#     runs ≈ batter_skill × batting_conditions(host region, batter home/away)
#            ÷ opposition_strength(opposition, host region)
#
# Each factor is estimated as actual ÷ expected given the other two, so
# opposition strength is judged against what THOSE batters normally score
# (fixes associates looking tough just because weaker batters face them).
#
# Time safety: one pass in date order, Elo-style. For every match date the
# ratings are READ from running totals built only from earlier dates,
# written onto that date's innings, and only then are the running totals
# UPDATED with those innings. Nothing computed for date t can see date t
# or later.
#
# Recency: every running total decays exponentially (half-lives below).
# Implemented by adding each innings with weight 2^(days_since_start /
# half_life) and multiplying by 2^(-today / half_life) when reading, so
# ratings change smoothly instead of dropping a series on one date.
#
# Vocabulary used throughout:
#   scoring ratio  → actual ÷ expected runs for the batters involved
#                    (> 1 means they scored more than their norm)
#   strength       → 1 ÷ scoring ratio of batters facing an opposition
#                    (> 1 means a tougher attack)
#   applied strength → strength^β, the calibrated version used inside the
#                    model (β = opp_strength_exponent)
#   shrinkage      → (sample · observed + prior_weight · prior) / (sample + prior_weight)
#                    prior weights are in dismissals or balls faced, as named
#
# Note: the innings tables only contain qualifying batters, so "era
# average" means the average of established international batters.
import numpy as np
import pandas as pd

# ── Tunable parameters (all of these get tuned in the backtest later) ────
DEFAULT_PARAMS = {
    # Half-lives in days for each set of running totals
    "half_life_days_opposition": 548,    # ~18 months — attacks turn over quickly
    "half_life_days_conditions": 1096,   # ~3 years — pitches change slowly
    "half_life_days_era":        1096,
    "half_life_days_batter":     1096,

    # Shrinkage prior weights for batter skill
    "batter_avg_prior_dismissals":     10,   # toward era average
    "batter_dismissal_prior_innings":  10,   # toward era dismissal rate
    "batter_sr_prior_balls":           500,  # toward era strike rate

    # Shrinkage prior weights for opposition strength
    # (hierarchy: group → team → team × host region)
    "opp_group_prior_dismissals":          200,   # Test nations vs associates, toward 1.0
    "opp_team_prior_dismissals":           50,    # team toward its group
    "opp_associate_team_prior_dismissals": 150,   # associates lean harder on their group
    "opp_team_region_prior_dismissals":    30,    # team × region toward the team
    "opp_group_prior_balls":               4000,
    "opp_team_prior_balls":                1000,
    "opp_associate_team_prior_balls":      3000,
    "opp_team_region_prior_balls":         600,

    # Shrinkage prior weights for batting conditions
    # (hierarchy: region → region × batter home/away)
    "cond_region_prior_dismissals":        200,   # toward 1.0
    "cond_region_home_prior_dismissals":   100,   # toward the region
    "cond_region_prior_balls":             4000,
    "cond_region_home_prior_balls":        2000,

    # Shrinkage prior weights for era baselines (toward ERA_PRIOR)
    "era_prior_dismissals":  100,
    "era_prior_balls":       2000,

    # ODI/T20I: weight of the average component in the composite strength
    # (the strike rate component gets 1 - this)
    "composite_avg_weight":  0.5,

    # Calibration exponent β: wherever a strength rating is USED (expected
    # runs, adjusted runs, batter skill and conditions updates) the model
    # applies strength^β. 1.0 = full rating, 0 = ignore opposition. Below 1
    # corrects for extreme ratings being partly luck (regression to the
    # mean). The published opp_strength columns are always the raw rating.
    "opp_strength_exponent": 1.0,

    # ODI/T20I: weight of innings vs associates when learning batter skill.
    # Below 1 anchors skill to Test-nation opposition, so associates are
    # rated on the same scale instead of against batters who mostly face them.
    "associate_innings_skill_weight": 0.5,
}

# Per-format overrides of DEFAULT_PARAMS, set from the tuning run in
# modeling/validate_opposition_strength.py: tuned on earlier years, kept
# because they also beat DEFAULT_PARAMS on later years the search never saw
#   Test: tuned 1990–2009, confirmed 2010+  (deviance gain CI [+0.069, +0.285])
#   ODI:  tuned 1990–2009, confirmed 2010+  (deviance gain CI [+0.073, +0.171])
#   T20I: tuned 2012–2018, confirmed 2019+  (deviance gain CI [-0.000, +0.149])
#         borderline, adopted anyway: with DEFAULT_PARAMS opposition
#         strength made T20I predictions worse than ignoring it
FORMAT_PARAMS = {
    "test": {
        "half_life_days_opposition":         1365,
        "half_life_days_conditions":         1301,
        "half_life_days_batter":             2736,
        "batter_avg_prior_dismissals":       19.4,
        "opp_team_prior_dismissals":         110.6,
        "opp_team_region_prior_dismissals":  251.0,
        "cond_region_home_prior_dismissals": 276.1,
        "opp_strength_exponent":             0.80,
    },
    "odi": {
        "half_life_days_opposition":         1261,
        "half_life_days_conditions":         1838,
        "half_life_days_batter":             999,
        "batter_avg_prior_dismissals":       8.5,
        "opp_team_prior_dismissals":         340.6,
        "opp_team_region_prior_dismissals":  176.4,
        "cond_region_home_prior_dismissals": 582.8,
        "opp_strength_exponent":             0.92,
    },
    "t20i": {
        "half_life_days_opposition":         3028,
        "half_life_days_conditions":         1160,
        "half_life_days_batter":             3546,
        "batter_avg_prior_dismissals":       9.6,
        "opp_team_prior_dismissals":         83.4,
        "opp_team_region_prior_dismissals":  260.5,
        "cond_region_home_prior_dismissals": 120.3,
        "opp_strength_exponent":             0.77,
    },
}

# Starting baselines before any data exists for a format
ERA_PRIOR = {
    "test": {"avg": 30.0, "sr": 45.0,  "dismissal_rate": 0.90},
    "odi":  {"avg": 30.0, "sr": 70.0,  "dismissal_rate": 0.85},
    "t20i": {"avg": 22.0, "sr": 120.0, "dismissal_rate": 0.80},
}

REGION_OF_COUNTRY = {
    # SENA
    "South Africa": "SENA", "England": "SENA",
    "New Zealand":  "SENA", "Australia": "SENA",
    # Asia (incl. Gulf and South-East Asian venues)
    "India": "Asia", "Pakistan": "Asia", "Sri Lanka": "Asia",
    "Bangladesh": "Asia", "UAE": "Asia", "Qatar": "Asia", "Oman": "Asia",
    "Malaysia": "Asia", "Singapore": "Asia", "Hong Kong": "Asia",
    "Thailand": "Asia", "China": "Asia", "Nepal": "Asia",
    "Afghanistan": "Asia",
    # Caribbean / Americas
    "West Indies": "Caribbean/Americas", "USA": "Caribbean/Americas",
    "Canada": "Caribbean/Americas", "Bermuda": "Caribbean/Americas",
    "Argentina": "Caribbean/Americas",
    # Everything else (Zimbabwe, Kenya, Namibia, Ireland, Scotland,
    # Netherlands, ...) falls through to "Other"
}

# Date each nation gained Test (full member) status
TEST_STATUS_FROM = {
    "England":      "1877-03-15", "Australia":   "1877-03-15",
    "South Africa": "1889-03-12", "West Indies": "1928-06-23",
    "New Zealand":  "1930-01-10", "India":       "1932-06-25",
    "Pakistan":     "1952-10-16", "Sri Lanka":   "1981-07-21",
    "Zimbabwe":     "1992-07-08", "Bangladesh":  "2000-06-26",
    "Ireland":      "2017-06-22", "Afghanistan": "2017-06-22",
}

# Composite sides — rated like any other team, never flagged as associates
REPRESENTATIVE_TEAMS = {"ICC World XI", "World-XI", "Asia XI", "Africa XI"}

# Keys of the running totals kept for every opposition / conditions entity.
# All are decayed, weighted sums over earlier batted innings.
AVG_TOTAL_KEYS = [
    "runs",                    # runs scored by batters in these innings
    "dismissals",              # times those batters were out
    "expected_runs",           # Σ P(dismissed) × expected average
    "expected_dismissals",     # Σ P(dismissed)
]
SR_TOTAL_KEYS = [
    "runs_with_balls",         # runs from innings where balls faced is recorded
    "expected_runs_with_balls",  # Σ expected strike rate × balls faced / 100
    "balls_faced",
]
BATTER_TOTAL_KEYS = [
    "adjusted_runs",           # runs × opp strength ÷ conditions (average track)
    "dismissals",
    "innings",
    "adjusted_runs_with_balls",  # runs × opp SR strength ÷ SR conditions
    "balls_faced",
]
ERA_TOTAL_KEYS = ["runs", "dismissals", "innings", "runs_with_balls", "balls_faced"]


# ── Helpers ───────────────────────────────────────────────────────────────

def _strip_opposition(opposition: pd.Series) -> pd.Series:
    """Statsguru format: "v Australia" → "Australia"."""
    return (
        opposition.astype(str).str.strip()
        .str.replace(r"^v\s+", "", regex=True)
    )


def associate_flag(team: pd.Series, date: pd.Series) -> pd.Series:
    """1 if the opposition did not have Test status on the match date."""
    test_status_date = pd.to_datetime(team.map(TEST_STATUS_FROM))
    is_representative = team.isin(REPRESENTATIVE_TEAMS)
    return (
        ~is_representative &
        (test_status_date.isna() | (date < test_status_date))
    ).astype(int)


def resolve_params(fmt_name: str, overrides: dict = None) -> dict:
    """DEFAULT_PARAMS ← FORMAT_PARAMS[fmt_name] ← overrides (later wins)."""
    return {**DEFAULT_PARAMS, **FORMAT_PARAMS.get(fmt_name, {}), **(overrides or {})}


def _zero_totals(n_entities: int, keys: list) -> dict:
    """One zeroed running-total array per key, indexed by entity code."""
    return {key: np.zeros(n_entities) for key in keys}


def _shrink_toward_prior(observed, sample_size, prior_weight, prior):
    """
    (sample · observed + prior_weight · prior) / (sample + prior_weight).
    Falls back to the prior where there is no usable observation.
    """
    usable = (sample_size > 0) & np.isfinite(observed) & (observed > 0)
    observed = np.where(usable, observed, 0.0)
    return np.where(
        usable,
        (sample_size * observed + prior_weight * prior) / (sample_size + prior_weight),
        prior,
    )


def _avg_scoring_ratio(totals, entity_idx, decay_to_today, prior_weight, prior):
    """
    Actual average ÷ expected average for the batters in these totals,
    (runs / dismissals) / (expected_runs / expected_dismissals),
    shrunk toward the prior by the decayed dismissal count.
    """
    runs        = totals["runs"][entity_idx]
    dismissals  = totals["dismissals"][entity_idx]
    expected    = totals["expected_runs"][entity_idx]
    expected_ds = totals["expected_dismissals"][entity_idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        observed = (runs * expected_ds) / (dismissals * expected)
    return _shrink_toward_prior(observed, dismissals * decay_to_today,
                                prior_weight, prior)


def _sr_scoring_ratio(totals, entity_idx, decay_to_today, prior_weight, prior):
    """
    Actual runs ÷ expected runs for the same balls faced,
    shrunk toward the prior by the decayed balls-faced count.
    """
    runs     = totals["runs_with_balls"][entity_idx]
    expected = totals["expected_runs_with_balls"][entity_idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        observed = runs / expected
    return _shrink_toward_prior(observed,
                                totals["balls_faced"][entity_idx] * decay_to_today,
                                prior_weight, prior)


# ── Main entry ────────────────────────────────────────────────────────────

def add_opposition_and_era_features(df: pd.DataFrame,
                                    fmt_name: str,
                                    params: dict = None) -> pd.DataFrame:
    """
    Adds to an innings DataFrame for a single format:
      opposition_team, host_region, is_home_batter, is_associate_opp
      era_avg, era_rpi, era_sr           → decayed format baselines
      batter_skill_avg                   → condition/opposition-adjusted skill before the innings
      batter_dismissal_prob              → P(batter is dismissed), shrunk toward the era rate
      cond_factor (+ cond_factor_sr)     → >1 means easier batting for this region × home/away
      opp_strength_avg (+ _sr)           → >1 means tougher than these batters' norm
      opp_strength                       → composite (Test: average only)
      opp_strength_overall               → same, ignoring host region
      opp_group_strength_avg             → pooled Test-nation or associate rating
                                           that thin team ratings shrink toward
      opp_sample_dismissals              → effective decayed sample behind the team rating
      expected_runs                      → skill × cond / strength^β × P(dismissed)
      adj_runs                           → runs × strength^β / cond (batted innings only)

    Parameters resolve as DEFAULT_PARAMS ← FORMAT_PARAMS[fmt_name] ← params.

    Requires: start_date (datetime), opposition, match_country, venue_type,
              player_id, runs_clean, not_out, bf, did_not_bat.
    """
    params = resolve_params(fmt_name, params)
    era_prior = ERA_PRIOR[fmt_name]
    is_limited_overs = fmt_name != "test"

    df = df.copy()
    df["opposition_team"]  = _strip_opposition(df["opposition"])
    df["host_region"]      = df["match_country"].map(REGION_OF_COUNTRY).fillna("Other")
    df["is_home_batter"]   = (df["venue_type"] == "home").astype(int)
    df["is_associate_opp"] = associate_flag(df["opposition_team"], df["start_date"])

    has_date = df["start_date"].notna()
    dated_innings = df[has_date]
    n_innings = len(dated_innings)

    # ── Integer codes for every entity that keeps running totals ─────────
    batter_idx = pd.factorize(dated_innings["player_id"])[0]
    opp_team_idx = pd.factorize(dated_innings["opposition_team"])[0]
    opp_team_region_idx = pd.factorize(
        dated_innings["opposition_team"] + "|" + dated_innings["host_region"])[0]
    region_idx = pd.factorize(dated_innings["host_region"])[0]
    region_home_idx = pd.factorize(
        dated_innings["host_region"] + "|" + dated_innings["is_home_batter"].astype(str))[0]

    # ── Per-innings arrays ─────────────────────────────────────────────────
    is_batted = ((dated_innings["did_not_bat"] == 0) &
                 dated_innings["runs_clean"].notna()).to_numpy()
    runs = np.where(is_batted, dated_innings["runs_clean"].fillna(0).to_numpy(float), 0.0)
    is_dismissed = np.where(is_batted,
                            1.0 - dated_innings["not_out"].fillna(0).to_numpy(float), 0.0)
    balls_faced = dated_innings["bf"].to_numpy(float)
    has_balls_faced = is_batted & np.isfinite(balls_faced) & (balls_faced > 0)
    balls_faced = np.where(has_balls_faced, balls_faced, 0.0)
    runs_with_balls = np.where(has_balls_faced, runs, 0.0)

    # ODI/T20I: innings against associates never shape the era baseline
    # and count only partially towards batter skill
    is_vs_associate = is_limited_overs & dated_innings["is_associate_opp"].to_numpy(bool)
    counts_toward_era = is_batted & ~is_vs_associate
    skill_update_weight = np.where(
        is_vs_associate, params["associate_innings_skill_weight"], 1.0)

    # Opposition group by status on the match date: 0 = Test nation, 1 = associate
    opp_group_idx = is_vs_associate.astype(int)
    opp_team_prior_dismissals = np.where(
        is_vs_associate,
        params["opp_associate_team_prior_dismissals"],
        params["opp_team_prior_dismissals"])
    opp_team_prior_balls = np.where(
        is_vs_associate,
        params["opp_associate_team_prior_balls"],
        params["opp_team_prior_balls"])

    # ── Process match dates in order ───────────────────────────────────────
    days_since_start = (dated_innings["start_date"] -
                        dated_innings["start_date"].min()).dt.days.to_numpy(float)
    date_order = np.argsort(days_since_start, kind="stable")
    _, match_day_starts = np.unique(days_since_start[date_order], return_index=True)
    match_day_ends = np.append(match_day_starts[1:], n_innings)

    # ── Running totals (state) ─────────────────────────────────────────────
    batter_totals          = _zero_totals(batter_idx.max() + 1, BATTER_TOTAL_KEYS)
    opp_group_totals       = _zero_totals(2, AVG_TOTAL_KEYS + SR_TOTAL_KEYS)
    opp_team_totals        = _zero_totals(opp_team_idx.max() + 1, AVG_TOTAL_KEYS + SR_TOTAL_KEYS)
    opp_team_region_totals = _zero_totals(opp_team_region_idx.max() + 1,
                                          AVG_TOTAL_KEYS + SR_TOTAL_KEYS)
    region_cond_totals      = _zero_totals(region_idx.max() + 1, AVG_TOTAL_KEYS + SR_TOTAL_KEYS)
    region_home_cond_totals = _zero_totals(region_home_idx.max() + 1,
                                           AVG_TOTAL_KEYS + SR_TOTAL_KEYS)
    era_totals = {key: 0.0 for key in ERA_TOTAL_KEYS}

    features = {key: np.full(n_innings, np.nan) for key in [
        "era_avg", "era_rpi", "era_sr", "batter_skill_avg", "batter_dismissal_prob",
        "cond_factor", "cond_factor_sr",
        "opp_strength_avg", "opp_strength_sr",
        "opp_strength", "opp_strength_overall", "opp_group_strength_avg",
        "opp_sample_dismissals", "expected_runs", "adj_runs",
    ]}

    half_life_days = {
        "opposition": params["half_life_days_opposition"],
        "conditions": params["half_life_days_conditions"],
        "era":        params["half_life_days_era"],
        "batter":     params["half_life_days_batter"],
    }

    for day_start, day_end in zip(match_day_starts, match_day_ends):
        today_rows = date_order[day_start:day_end]
        today = days_since_start[today_rows[0]]
        # Totals are stored with weight 2^(day_added / half_life);
        # multiplying by decay_to_today turns them into decayed sums as of today
        decay_to_today = {name: 2.0 ** (-today / h) for name, h in half_life_days.items()}
        weight_today   = {name: 2.0 ** (today / h)  for name, h in half_life_days.items()}

        # ── READ: everything below uses totals from earlier dates only ────
        era_today = {key: value * decay_to_today["era"] for key, value in era_totals.items()}
        era_avg = ((era_today["runs"] + params["era_prior_dismissals"] * era_prior["avg"]) /
                   (era_today["dismissals"] + params["era_prior_dismissals"]))
        era_dismissal_rate = (
            (era_today["dismissals"] +
             params["era_prior_dismissals"] * era_prior["dismissal_rate"]) /
            (era_today["innings"] + params["era_prior_dismissals"]))
        era_sr = 100 * (
            (era_today["runs_with_balls"] + params["era_prior_balls"] * era_prior["sr"] / 100) /
            (era_today["balls_faced"] + params["era_prior_balls"]))

        # Batter skill, shrunk toward the era norms
        batters_today = batter_idx[today_rows]
        batter_decay = decay_to_today["batter"]
        batter_adj_runs   = batter_totals["adjusted_runs"][batters_today] * batter_decay
        batter_dismissals = batter_totals["dismissals"][batters_today] * batter_decay
        batter_innings    = batter_totals["innings"][batters_today] * batter_decay
        batter_adj_runs_with_balls = (
            batter_totals["adjusted_runs_with_balls"][batters_today] * batter_decay)
        batter_balls = batter_totals["balls_faced"][batters_today] * batter_decay

        batter_skill_avg = (
            (batter_adj_runs + params["batter_avg_prior_dismissals"] * era_avg) /
            (batter_dismissals + params["batter_avg_prior_dismissals"]))
        batter_dismissal_prob = (
            (batter_dismissals + params["batter_dismissal_prior_innings"] * era_dismissal_rate) /
            (batter_innings + params["batter_dismissal_prior_innings"]))
        batter_skill_sr = 100 * (
            (batter_adj_runs_with_balls + params["batter_sr_prior_balls"] * era_sr / 100) /
            (batter_balls + params["batter_sr_prior_balls"]))

        # Batting conditions: actual ÷ expected (skill ÷ strength),
        # region → region × batter home/away
        regions_today      = region_idx[today_rows]
        region_homes_today = region_home_idx[today_rows]
        cond_decay = decay_to_today["conditions"]
        region_cond_avg = _avg_scoring_ratio(
            region_cond_totals, regions_today, cond_decay,
            params["cond_region_prior_dismissals"], 1.0)
        region_home_cond_avg = _avg_scoring_ratio(
            region_home_cond_totals, region_homes_today, cond_decay,
            params["cond_region_home_prior_dismissals"], region_cond_avg)

        # Opposition: scoring ratio of batters facing them, actual ÷ expected
        # (skill × conditions), group → team → team × host region
        opp_groups_today       = opp_group_idx[today_rows]
        opp_teams_today        = opp_team_idx[today_rows]
        opp_team_regions_today = opp_team_region_idx[today_rows]
        opp_decay = decay_to_today["opposition"]
        group_scoring_ratio_avg = _avg_scoring_ratio(
            opp_group_totals, opp_groups_today, opp_decay,
            params["opp_group_prior_dismissals"], 1.0)
        team_scoring_ratio_avg = _avg_scoring_ratio(
            opp_team_totals, opp_teams_today, opp_decay,
            opp_team_prior_dismissals[today_rows], group_scoring_ratio_avg)
        team_region_scoring_ratio_avg = _avg_scoring_ratio(
            opp_team_region_totals, opp_team_regions_today, opp_decay,
            params["opp_team_region_prior_dismissals"], team_scoring_ratio_avg)
        opp_strength_avg      = 1.0 / team_region_scoring_ratio_avg
        opp_team_strength_avg = 1.0 / team_scoring_ratio_avg

        if is_limited_overs:
            region_cond_sr = _sr_scoring_ratio(
                region_cond_totals, regions_today, cond_decay,
                params["cond_region_prior_balls"], 1.0)
            region_home_cond_sr = _sr_scoring_ratio(
                region_home_cond_totals, region_homes_today, cond_decay,
                params["cond_region_home_prior_balls"], region_cond_sr)

            group_scoring_ratio_sr = _sr_scoring_ratio(
                opp_group_totals, opp_groups_today, opp_decay,
                params["opp_group_prior_balls"], 1.0)
            team_scoring_ratio_sr = _sr_scoring_ratio(
                opp_team_totals, opp_teams_today, opp_decay,
                opp_team_prior_balls[today_rows], group_scoring_ratio_sr)
            team_region_scoring_ratio_sr = _sr_scoring_ratio(
                opp_team_region_totals, opp_team_regions_today, opp_decay,
                params["opp_team_region_prior_balls"], team_scoring_ratio_sr)
            opp_strength_sr      = 1.0 / team_region_scoring_ratio_sr
            opp_team_strength_sr = 1.0 / team_scoring_ratio_sr

            # Geometric blend so neither component swamps the other
            avg_weight = params["composite_avg_weight"]
            opp_strength = np.exp(avg_weight * np.log(opp_strength_avg) +
                                  (1 - avg_weight) * np.log(opp_strength_sr))
            opp_strength_overall = np.exp(avg_weight * np.log(opp_team_strength_avg) +
                                          (1 - avg_weight) * np.log(opp_team_strength_sr))
        else:
            # Test: strike rate plays no part in strength or conditions
            region_home_cond_sr = opp_strength_sr = np.ones(len(today_rows))
            opp_strength, opp_strength_overall = opp_strength_avg, opp_team_strength_avg

        # Calibrated strength — what gets applied wherever a rating is used
        exponent = params["opp_strength_exponent"]
        applied_strength_avg = opp_strength_avg ** exponent
        applied_strength_sr  = opp_strength_sr ** exponent

        features["era_avg"][today_rows]                = era_avg
        features["era_rpi"][today_rows]                = era_avg * era_dismissal_rate
        features["era_sr"][today_rows]                 = era_sr
        features["batter_skill_avg"][today_rows]       = batter_skill_avg
        features["batter_dismissal_prob"][today_rows]  = batter_dismissal_prob
        features["cond_factor"][today_rows]            = region_home_cond_avg
        features["opp_strength_avg"][today_rows]       = opp_strength_avg
        features["opp_strength"][today_rows]           = opp_strength
        features["opp_strength_overall"][today_rows]   = opp_strength_overall
        features["opp_group_strength_avg"][today_rows] = 1.0 / group_scoring_ratio_avg
        features["opp_sample_dismissals"][today_rows]  = (
            opp_team_totals["dismissals"][opp_teams_today] * opp_decay)
        features["expected_runs"][today_rows] = (
            batter_skill_avg * region_home_cond_avg / applied_strength_avg * batter_dismissal_prob)
        if is_limited_overs:
            features["cond_factor_sr"][today_rows]  = region_home_cond_sr
            features["opp_strength_sr"][today_rows] = opp_strength_sr

        # ── UPDATE: fold today's batted innings into the running totals ───
        batted_today = is_batted[today_rows]
        if not batted_today.any():
            continue
        batted_rows = today_rows[batted_today]

        # Today's values for batted innings only
        skill_avg      = batter_skill_avg[batted_today]
        skill_sr       = batter_skill_sr[batted_today]
        dismissal_prob = batter_dismissal_prob[batted_today]
        cond_avg       = region_home_cond_avg[batted_today]
        cond_sr        = region_home_cond_sr[batted_today]
        strength_avg   = applied_strength_avg[batted_today]
        strength_sr    = applied_strength_sr[batted_today]
        runs_today            = runs[batted_rows]
        dismissed_today       = is_dismissed[batted_rows]
        balls_today           = balls_faced[batted_rows]
        runs_with_balls_today = runs_with_balls[batted_rows]

        # A 30 against a 1.2-strength attack in neutral conditions counts as 36
        adj_runs = runs_today * strength_avg / cond_avg
        features["adj_runs"][batted_rows] = adj_runs

        batters = batter_idx[batted_rows]
        batter_weight = weight_today["batter"] * skill_update_weight[batted_rows]
        np.add.at(batter_totals["adjusted_runs"], batters, batter_weight * adj_runs)
        np.add.at(batter_totals["dismissals"],    batters, batter_weight * dismissed_today)
        np.add.at(batter_totals["innings"],       batters, batter_weight)
        np.add.at(batter_totals["adjusted_runs_with_balls"], batters,
                  batter_weight * runs_with_balls_today * strength_sr / cond_sr)
        np.add.at(batter_totals["balls_faced"],   batters, batter_weight * balls_today)

        # Opposition totals expect skill × conditions;
        # conditions totals expect skill ÷ opposition strength
        expected_avg_vs_opp  = skill_avg * cond_avg
        expected_sr_vs_opp   = skill_sr * cond_sr
        expected_avg_in_cond = skill_avg / strength_avg
        expected_sr_in_cond  = skill_sr / strength_sr
        for totals, entity_idx, weight, expected_avg, expected_sr in [
            (opp_group_totals,        opp_group_idx[batted_rows],
             weight_today["opposition"], expected_avg_vs_opp,  expected_sr_vs_opp),
            (opp_team_totals,         opp_team_idx[batted_rows],
             weight_today["opposition"], expected_avg_vs_opp,  expected_sr_vs_opp),
            (opp_team_region_totals,  opp_team_region_idx[batted_rows],
             weight_today["opposition"], expected_avg_vs_opp,  expected_sr_vs_opp),
            (region_cond_totals,      region_idx[batted_rows],
             weight_today["conditions"], expected_avg_in_cond, expected_sr_in_cond),
            (region_home_cond_totals, region_home_idx[batted_rows],
             weight_today["conditions"], expected_avg_in_cond, expected_sr_in_cond),
        ]:
            np.add.at(totals["runs"],                entity_idx, weight * runs_today)
            np.add.at(totals["dismissals"],          entity_idx, weight * dismissed_today)
            np.add.at(totals["expected_runs"],       entity_idx,
                      weight * dismissal_prob * expected_avg)
            np.add.at(totals["expected_dismissals"], entity_idx, weight * dismissal_prob)
            np.add.at(totals["runs_with_balls"],     entity_idx, weight * runs_with_balls_today)
            np.add.at(totals["expected_runs_with_balls"], entity_idx,
                      weight * expected_sr * balls_today / 100)
            np.add.at(totals["balls_faced"],         entity_idx, weight * balls_today)

        in_era = counts_toward_era[batted_rows]
        era_weight = weight_today["era"]
        era_totals["runs"]            += era_weight * runs_today[in_era].sum()
        era_totals["dismissals"]      += era_weight * dismissed_today[in_era].sum()
        era_totals["innings"]         += era_weight * in_era.sum()
        era_totals["runs_with_balls"] += era_weight * runs_with_balls_today[in_era].sum()
        era_totals["balls_faced"]     += era_weight * balls_today[in_era].sum()

    for column, values in features.items():
        df.loc[has_date, column] = np.round(values, 4)
    return df


if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from exploratory_data_analysis.data_prep import load_enriched

    pd.set_option("display.width", 200)

    for fmt in ["test", "odi", "t20i"]:
        df = load_enriched(fmt)
        df["era_5yr_start"] = (df["match_year"] // 5 * 5).astype("Int64")
        print(f"\n{'='*70}\n{fmt.upper()}\n{'='*70}")

        other_region_countries = df.loc[df["host_region"] == "Other", "match_country"].unique()
        print(f"\nCountries in 'Other' region: {sorted(map(str, other_region_countries))}")

        era_cols = ["era_avg", "era_rpi"] + (["era_sr"] if fmt != "test" else [])
        print("\nEra baselines by 5-year bucket:")
        print(df.groupby("era_5yr_start")[era_cols].mean().round(2).T.to_string())

        recent = df[df["match_year"].between(2015, 2024) & (df["did_not_bat"] == 0)]

        print("\nOpposition strength 2015–2024 (>1 = tougher than these batters' norm):")
        strength_cols = ["opp_strength", "opp_strength_overall", "opp_strength_avg"]
        if fmt != "test":
            strength_cols.append("opp_strength_sr")
        strength_table = recent.groupby("opposition_team").agg(
            **{col: (col, "mean") for col in strength_cols},
            innings=("opp_strength", "size"),
            associate=("is_associate_opp", "max"),
        ).query("innings >= 40").sort_values("opp_strength_overall", ascending=False)
        print(strength_table.round(3).to_string())

        print("\nFull-member strength by host region, 2015–2024 (blank = < 30 innings):")
        full_members = recent[recent["is_associate_opp"] == 0]
        innings_counts = full_members.pivot_table(
            index="opposition_team", columns="host_region",
            values="opp_strength", aggfunc="size")
        strength_means = full_members.pivot_table(
            index="opposition_team", columns="host_region",
            values="opp_strength", aggfunc="mean")
        print(strength_means.where(innings_counts >= 30).round(3).to_string())

        print("\nBatting conditions, 2015–2024 (>1 = easier):")
        print(recent.pivot_table(index="host_region", columns="is_home_batter",
                                 values="cond_factor", aggfunc="mean")
              .rename(columns={0: "away", 1: "home"}).round(3).to_string())

        print("\nMean opp_strength by old hand-coded tier:")
        print(df.groupby("opposition_tier")["opp_strength"]
              .agg(["mean", "count"]).round(3).to_string())
