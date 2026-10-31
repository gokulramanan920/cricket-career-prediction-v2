# config.py
FORMAT_THRESHOLDS = {
    "1": {"name": "test",  "min_runs": 2000, "min_innings": 50},
    "2": {"name": "odi",   "min_runs": 1500, "min_innings": 40},
    "3": {"name": "t20i",  "min_runs": 1000, "min_innings": 30},
}

ICC_FULL_MEMBERS = {
    "India", "Australia", "England", "Pakistan",
    "South Africa", "New Zealand", "Sri Lanka",
    "West Indies", "Bangladesh", "Zimbabwe",
    "Afghanistan", "Ireland"
}

COUNTRY_CODE_MAP = {
    "IND": "India",     "AUS": "Australia",
    "ENG": "England",   "PAK": "Pakistan",
    "SA":  "South Africa", "NZ": "New Zealand",
    "SL":  "Sri Lanka", "WI":  "West Indies",
    "BAN": "Bangladesh","ZIM": "Zimbabwe",
    "AFG": "Afghanistan","IRE": "Ireland",
}

REPRESENTATIVE_TEAM_CODES = {"ICC", "Asia", "Afr", "Africa", "World"}

# Statsguru runs-column values meaning the player did not bat
# (absent = absent hurt/ill, sub = replaced by a substitute)
DNB_MARKERS = {"DNB", "TDNB", "-", "", "absent", "sub"}