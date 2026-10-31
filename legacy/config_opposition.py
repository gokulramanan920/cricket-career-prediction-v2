import pandas as pd

# config_opposition.py

# ── Era-based country strength tiers ─────────────────────────────────────
# Methodology:
#   2003+ (Test), 2004+ (ODI), 2012+ (T20I):
#     Based on average ICC rankings within each 5-year window
#     Source: ICC rankings historical data
#   Pre-ranking era:
#     Based on series results, bilateral records, and historical consensus
#
# Tier 1 = Top 4 in format during era (elite)
# Tier 2 = Ranked 5-8 (competitive)  
# Tier 3 = Ranked 9+ (developing/associate)
#
# Key note: 5-year windows ensure consistency across all formats
# Era format: (format, 'YYYY-YYYY')

COUNTRY_STRENGTH = {

    # ── TEST CRICKET ──────────────────────────────────────────────────────

    ("test", "1950-1954"): {
        "Australia":     1,  # Bradman era ending, still dominant
        "England":       1,  # Strong post-war
        "West Indies":   2,  # Emerging powerhouse
        "South Africa":  2,  # Competitive pre-isolation
        "India":         3,  # Early Test nation
        "Pakistan":      3,  # Joined Tests 1952
        "New Zealand":   3,  # Weak era
        "Sri Lanka":     3,  # Not yet Test nation
        "Zimbabwe":      3,
        "Bangladesh":    3,
        "Afghanistan":   3,
        "Ireland":       3,
    },
    ("test", "1955-1959"): {
        "England":       1,
        "Australia":     1,
        "South Africa":  1,  # Strong before isolation
        "West Indies":   2,
        "India":         2,
        "Pakistan":      2,  # Improving rapidly
        "New Zealand":   3,
        "Sri Lanka":     3,
        "Zimbabwe":      3,
        "Bangladesh":    3,
        "Afghanistan":   3,
        "Ireland":       3,
    },
    ("test", "1960-1964"): {
        "Australia":     1,
        "England":       1,
        "West Indies":   1,  # Worrell era — genuine world class
        "South Africa":  2,  # Last era before isolation
        "Pakistan":      2,
        "India":         2,
        "New Zealand":   3,
        "Sri Lanka":     3,
        "Zimbabwe":      3,
        "Bangladesh":    3,
        "Afghanistan":   3,
        "Ireland":       3,
    },
    ("test", "1965-1969"): {
        "Australia":     1,
        "West Indies":   1,  # Sobers era
        "England":       1,
        "South Africa":  1,  # Still elite before 1970 ban
        "India":         2,
        "Pakistan":      2,
        "New Zealand":   3,
        "Sri Lanka":     3,
        "Zimbabwe":      3,
        "Bangladesh":    3,
        "Afghanistan":   3,
        "Ireland":       3,
    },
    ("test", "1970-1974"): {
        "Australia":     1,  # Chappell era beginning
        "West Indies":   1,  # Roberts/Holding era approaching
        "England":       1,
        "India":         2,  # 1971 landmark wins
        "Pakistan":      2,
        "New Zealand":   2,  # Improving
        "South Africa":  3,  # Banned from international cricket
        "Sri Lanka":     3,
        "Zimbabwe":      3,
        "Bangladesh":    3,
        "Afghanistan":   3,
        "Ireland":       3,
    },
    ("test", "1975-1979"): {
        "West Indies":   1,  # Beginning of dominant era
        "Australia":     1,  # Lillee/Thomson
        "England":       2,
        "India":         2,
        "Pakistan":      2,
        "New Zealand":   2,  # Hadlee emerging
        "South Africa":  3,  # Still banned
        "Sri Lanka":     3,
        "Zimbabwe":      3,
        "Bangladesh":    3,
        "Afghanistan":   3,
        "Ireland":       3,
    },
    ("test", "1980-1984"): {
        "West Indies":   1,  # At absolute peak — Marshall/Holding/Garner/Roberts
        "Australia":     1,
        "England":       2,
        "India":         2,  # 1983 WC winners
        "Pakistan":      2,  # Imran Khan era
        "New Zealand":   2,  # Hadlee
        "South Africa":  3,  # Banned
        "Sri Lanka":     3,  # Just got Test status 1982
        "Zimbabwe":      3,
        "Bangladesh":    3,
        "Afghanistan":   3,
        "Ireland":       3,
    },
    ("test", "1985-1989"): {
        "West Indies":   1,  # Still dominant
        "Australia":     1,  # Border era
        "Pakistan":      1,  # Imran/Wasim/Waqar
        "England":       2,
        "India":         2,
        "New Zealand":   2,  # Hadlee at peak
        "South Africa":  3,  # Still banned until 1991
        "Sri Lanka":     3,
        "Zimbabwe":      3,
        "Bangladesh":    3,
        "Afghanistan":   3,
        "Ireland":       3,
    },
    ("test", "1990-1994"): {
        "Australia":     1,  # Taylor/Waugh/Warne era starting
        "West Indies":   1,  # Fading but still strong
        "Pakistan":      1,  # 1992 WC, Wasim/Waqar peak
        "South Africa":  2,  # Readmitted 1991, immediate competitiveness
        "England":       2,
        "India":         2,
        "New Zealand":   2,
        "Sri Lanka":     2,  # Improving rapidly
        "Zimbabwe":      3,  # Test status 1992
        "Bangladesh":    3,
        "Afghanistan":   3,
        "Ireland":       3,
    },
    ("test", "1995-1999"): {
        "Australia":     1,  # Best team in world — dominant era
        "South Africa":  1,  # Established elite
        "Pakistan":      1,
        "West Indies":   2,  # Declining
        "England":       2,
        "India":         2,
        "Sri Lanka":     2,  # 1996 WC winners, Murali/Jayasuriya
        "New Zealand":   2,
        "Zimbabwe":      3,
        "Bangladesh":    3,
        "Afghanistan":   3,
        "Ireland":       3,
    },
    ("test", "2000-2004"): {
        "Australia":     1,  # ICC #1, peak dominance
        "South Africa":  1,
        "India":         1,  # Dravid/Tendulkar/Laxman peak
        "England":       2,
        "Pakistan":      2,
        "Sri Lanka":     2,
        "West Indies":   2,
        "New Zealand":   2,
        "Zimbabwe":      3,
        "Bangladesh":    3,  # Test status 2000
        "Afghanistan":   3,
        "Ireland":       3,
    },
    ("test", "2005-2009"): {
        "Australia":     1,  # Still #1 though declining
        "South Africa":  1,
        "India":         1,
        "England":       1,  # 2005 Ashes — returned to elite
        "Pakistan":      2,
        "Sri Lanka":     2,
        "New Zealand":   2,
        "West Indies":   2,
        "Zimbabwe":      3,
        "Bangladesh":    3,
        "Afghanistan":   3,
        "Ireland":       3,
    },
    ("test", "2010-2014"): {
        "South Africa":  1,  # ICC #1 for most of this era
        "Australia":     1,
        "England":       1,  # Cook era, strong
        "India":         1,  # Still world class
        "Pakistan":      2,
        "New Zealand":   2,
        "Sri Lanka":     2,
        "West Indies":   2,
        "Bangladesh":    3,
        "Zimbabwe":      3,
        "Afghanistan":   3,
        "Ireland":       3,
    },
    ("test", "2015-2019"): {
        "Australia":     1,
        "India":         1,  # Rising to #1
        "South Africa":  1,
        "New Zealand":   1,  # Williamson era — consistent #3-4
        "England":       2,
        "Pakistan":      2,
        "Sri Lanka":     2,
        "West Indies":   2,
        "Bangladesh":    2,  # Improved significantly
        "Zimbabwe":      3,
        "Afghanistan":   3,
        "Ireland":       3,
    },
    ("test", "2020-2024"): {
        "Australia":     1,  # #1 for most of era
        "India":         1,
        "England":       1,  # Bazball era
        "New Zealand":   1,
        "South Africa":  1,
        "Pakistan":      2,
        "Sri Lanka":     2,
        "West Indies":   2,
        "Bangladesh":    2,
        "Zimbabwe":      3,
        "Afghanistan":   3,
        "Ireland":       3,
    },
    ("test", "2025-2029"): {
        "Australia":     1,
        "India":         1,
        "England":       1,
        "New Zealand":   1,
        "South Africa":  1,
        "Pakistan":      2,
        "Sri Lanka":     2,
        "West Indies":   2,
        "Bangladesh":    2,
        "Zimbabwe":      3,
        "Afghanistan":   3,
        "Ireland":       3,
    },

    # ── ODI CRICKET ──────────────────────────────────────────────────────

    ("odi", "1970-1974"): {
        "England":       1,  # Hosted first ODI 1971
        "Australia":     1,
        "West Indies":   2,
        "India":         2,
        "Pakistan":      2,
        "New Zealand":   3,
        "Sri Lanka":     3,
        "South Africa":  3,  # Banned
        "Zimbabwe":      3,
        "Bangladesh":    3,
        "Afghanistan":   3,
        "Ireland":       3,
    },
    ("odi", "1975-1979"): {
        "West Indies":   1,  # 1975 + 1979 WC winners
        "Australia":     1,
        "England":       2,
        "Pakistan":      2,
        "India":         2,
        "New Zealand":   2,
        "Sri Lanka":     3,
        "South Africa":  3,
        "Zimbabwe":      3,
        "Bangladesh":    3,
        "Afghanistan":   3,
        "Ireland":       3,
    },
    ("odi", "1980-1984"): {
        "West Indies":   1,  # Dominant
        "Australia":     1,
        "Pakistan":      2,
        "England":       2,
        "India":         2,  # 1983 WC winners
        "New Zealand":   2,
        "Sri Lanka":     3,
        "South Africa":  3,
        "Zimbabwe":      3,
        "Bangladesh":    3,
        "Afghanistan":   3,
        "Ireland":       3,
    },
    ("odi", "1985-1989"): {
        "Australia":     1,  # Dominant ODI side
        "West Indies":   1,
        "Pakistan":      1,  # Imran era
        "India":         2,
        "England":       2,
        "New Zealand":   2,
        "Sri Lanka":     3,
        "South Africa":  3,
        "Zimbabwe":      3,
        "Bangladesh":    3,
        "Afghanistan":   3,
        "Ireland":       3,
    },
    ("odi", "1990-1994"): {
        "Pakistan":      1,  # 1992 WC winners
        "Australia":     1,
        "West Indies":   2,
        "South Africa":  2,  # Readmitted 1991
        "India":         2,
        "England":       2,
        "New Zealand":   2,
        "Sri Lanka":     2,  # Improving
        "Zimbabwe":      3,
        "Bangladesh":    3,
        "Afghanistan":   3,
        "Ireland":       3,
    },
    ("odi", "1995-1999"): {
        "Sri Lanka":     1,  # 1996 WC winners — Jayasuriya revolution
        "Australia":     1,  # 1987 + 1999 WC winners
        "South Africa":  1,
        "Pakistan":      1,
        "West Indies":   2,
        "India":         2,
        "New Zealand":   2,
        "England":       2,
        "Zimbabwe":      3,
        "Bangladesh":    3,
        "Afghanistan":   3,
        "Ireland":       3,
    },
    ("odi", "2000-2004"): {
        "Australia":     1,  # Dominant — best ODI team ever
        "South Africa":  1,
        "India":         1,  # 2003 WC finalists
        "Sri Lanka":     1,
        "Pakistan":      2,
        "New Zealand":   2,
        "West Indies":   2,
        "England":       2,
        "Zimbabwe":      3,
        "Bangladesh":    3,
        "Afghanistan":   3,
        "Ireland":       3,
    },
    ("odi", "2005-2009"): {
        "Australia":     1,  # 2007 WC winners, ICC #1
        "India":         1,
        "South Africa":  1,
        "Sri Lanka":     1,  # 2007 WC finalists
        "Pakistan":      2,
        "New Zealand":   2,
        "England":       2,
        "West Indies":   2,
        "Bangladesh":    3,
        "Zimbabwe":      3,
        "Afghanistan":   3,
        "Ireland":       3,
    },
    ("odi", "2010-2014"): {
        "India":         1,  # 2011 WC winners, ICC #1
        "Australia":     1,
        "South Africa":  1,
        "Sri Lanka":     1,
        "England":       2,
        "Pakistan":      2,
        "New Zealand":   2,
        "West Indies":   2,
        "Bangladesh":    3,
        "Zimbabwe":      3,
        "Afghanistan":   3,
        "Ireland":       3,
    },
    ("odi", "2015-2019"): {
        "Australia":     1,  # 2015 WC winners
        "India":         1,
        "England":       1,  # 2019 WC winners, transformed ODI side
        "New Zealand":   1,  # 2015/2019 WC finalists
        "South Africa":  2,
        "Pakistan":      2,
        "Sri Lanka":     2,
        "West Indies":   2,
        "Bangladesh":    2,  # Competitive in this era
        "Afghanistan":   3,
        "Zimbabwe":      3,
        "Ireland":       3,
    },
    ("odi", "2020-2024"): {
        "India":         1,
        "Australia":     1,  # 2023 WC winners
        "New Zealand":   1,
        "South Africa":  1,
        "England":       2,
        "Pakistan":      2,
        "Bangladesh":    2,
        "Sri Lanka":     2,
        "West Indies":   2,
        "Afghanistan":   2,  # Now genuinely competitive
        "Zimbabwe":      3,
        "Ireland":       3,
    },
    ("odi", "2025-2029"): {
        "India":         1,
        "Australia":     1,
        "New Zealand":   1,
        "South Africa":  1,
        "England":       2,
        "Pakistan":      2,
        "Bangladesh":    2,
        "Sri Lanka":     2,
        "West Indies":   2,
        "Afghanistan":   2,
        "Zimbabwe":      3,
        "Ireland":       3,
    },

    # ── T20I CRICKET ─────────────────────────────────────────────────────
    # T20Is only from 2006 — pre-2006 doesn't exist

    ("t20i", "2005-2009"): {
        "India":         1,  # 2007 T20 WC winners
        "Pakistan":      1,  # 2009 T20 WC winners
        "Australia":     1,
        "South Africa":  1,
        "West Indies":   2,
        "England":       2,
        "Sri Lanka":     2,
        "New Zealand":   2,
        "Bangladesh":    3,
        "Zimbabwe":      3,
        "Afghanistan":   3,
        "Ireland":       3,
    },
    ("t20i", "2010-2014"): {
        "West Indies":   1,  # 2012 T20 WC winners
        "Sri Lanka":     1,  # 2014 T20 WC winners
        "India":         1,
        "Australia":     1,
        "England":       2,  # 2010 T20 WC winners
        "Pakistan":      2,
        "South Africa":  2,
        "New Zealand":   2,
        "Bangladesh":    3,
        "Zimbabwe":      3,
        "Afghanistan":   3,
        "Ireland":       3,
    },
    ("t20i", "2015-2019"): {
        "West Indies":   1,  # 2016 T20 WC winners
        "India":         1,
        "Australia":     1,
        "Pakistan":      1,
        "England":       1,
        "South Africa":  2,
        "New Zealand":   2,
        "Sri Lanka":     2,
        "Bangladesh":    2,
        "Afghanistan":   2,  # Competitive
        "Zimbabwe":      3,
        "Ireland":       3,
    },
    ("t20i", "2020-2024"): {
        "India":         1,  # 2024 T20 WC winners
        "Australia":     1,  # 2021 T20 WC winners
        "England":       1,  # 2022 T20 WC winners
        "New Zealand":   1,
        "South Africa":  1,
        "Pakistan":      2,
        "West Indies":   2,
        "Afghanistan":   2,
        "Bangladesh":    2,
        "Sri Lanka":     2,
        "Zimbabwe":      3,
        "Ireland":       3,
    },
    ("t20i", "2025-2029"): {
        "India":         1,
        "Australia":     1,
        "England":       1,
        "South Africa":  1,
        "New Zealand":   1,
        "Pakistan":      2,
        "West Indies":   2,
        "Afghanistan":   2,
        "Bangladesh":    2,
        "Sri Lanka":     2,
        "Zimbabwe":      3,
        "Ireland":       3,
    },
}


# ── Representative teams ──────────────────────────────────────────────────
# Asia XI, ICC World XI etc. — not a coherent national team
# Default to tier 2 since they contain strong players

REPRESENTATIVE_TEAMS = {
    "Asia XI", "ICC World XI", "Africa XI",
    "World XI", "ICC XI", "Rest of World"
}


def get_opposition_strength(opposition: str,
                             fmt: str,
                             year: int) -> int:
    """
    Returns opposition strength tier (1/2/3) for a given match.

    Args:
        opposition: opposition team string from Statsguru
                    e.g. "v Australia", "v West Indies"
        fmt:        format string: "test", "odi", "t20i"
        year:       year of the match (int)

    Returns:
        1 = Elite (top 4 in format during era)
        2 = Competitive (ranked 5-8)
        3 = Developing/Associate (ranked 9+)
    """

    # Strip leading "v " from opposition string
    team = opposition.strip()
    if team.startswith("v "):
        team = team[2:].strip()

    # Representative teams
    if team in REPRESENTATIVE_TEAMS:
        return 2

    # Find correct 5-year era bucket
    era_start = (year // 5) * 5
    era_end   = era_start + 4
    era_key   = f"{era_start}-{era_end}"

    lookup_key = (fmt.lower(), era_key)

    if lookup_key in COUNTRY_STRENGTH:
        tier = COUNTRY_STRENGTH[lookup_key].get(team, 3)
        return tier

    # Default for unrecognized era or team
    return 3


def encode_opposition_tier_column(df: pd.DataFrame,
                                   fmt: str) -> pd.DataFrame:
    """
    Adds opposition_tier column to a DataFrame of innings.
    Requires: opposition (str), start_date (datetime), format (str)
    """
    df = df.copy()
    df["start_date"] = pd.to_datetime(df["start_date"], errors="coerce")

    # Use match_year if already present (passed in from load_enriched)
    # otherwise compute it — never fill with fake year
    if "match_year" not in df.columns:
        df["match_year"] = [
            d.year if pd.notna(d) else None
            for d in df["start_date"]
        ]

    df["opposition_tier"] = df.apply(
        lambda row: get_opposition_strength(
            row["opposition"],
            fmt,
            int(row["match_year"]) if pd.notna(row["match_year"]) else 2000
        ),
        axis=1
    )

    # Do NOT drop match_year — caller may need it
    return df