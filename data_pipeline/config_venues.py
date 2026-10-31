import pandas as pd

# config_venues.py

VENUE_TO_COUNTRY = {

    # ── INDIA ─────────────────────────────────────────────────────────────
    "Wankhede":                             "India",
    "Eden Gardens":                         "India",
    "M Chinnaswamy Stadium":                "India",
    "Narendra Modi Stadium":                "India",
    "Arun Jaitley Stadium":                 "India",
    "Feroz Shah Kotla":                     "India",
    "MA Chidambaram Stadium":               "India",
    "Punjab Cricket Association Stadium":   "India",
    "IS Bindra Stadium":                    "India",
    "Rajiv Gandhi International Stadium":   "India",
    "Vidarbha Cricket Association Stadium": "India",
    "Holkar Cricket Stadium":               "India",
    "Sawai Mansingh Stadium":               "India",
    "Barabati Stadium":                     "India",
    "JSCA International Stadium":           "India",
    "Dr YS Rajasekhara Reddy Stadium":      "India",
    "Green Park":                           "India",
    "Barsapara Cricket Stadium":            "India",
    "Shaheed Veer Narayan Singh Stadium":   "India",
    "BRSABV Ekana Cricket Stadium":         "India",
    "Maharashtra Cricket Association Stadium": "India",
    "Saurashtra Cricket Association Stadium": "India",
    "Brabourne":                            "India",
    "Brabourne Stadium":                    "India",
    "Keenan Stadium":                       "India",
    "Captain Roop Singh Stadium":           "India",
    "Jawaharlal Nehru Stadium":             "India",
    "Subrata Roy Sahara Stadium":           "India",
    "Vidarbha Cricket Association Ground":  "India",
    "KL Saini Stadium":                     "India",
    "Lal Bahadur Shastri Stadium":          "India",
    "Nehru Stadium":                        "India",
    "Sector 16 Stadium":                    "India",
    "Fatorda Stadium":                      "India",
    "Chennai":                              "India",
    "Mumbai":                               "India",
    "Bengaluru":                            "India",
    "Kolkata":                              "India",
    "Delhi":                                "India",
    "New Delhi":                            "India",
    "Hyderabad":                            "India",
    "Hyderabad (Deccan)":                   "India",
    "Ahmedabad":                            "India",
    "Nagpur":                               "India",
    "Mohali":                               "India",
    "Jaipur":                               "India",
    "Kanpur":                               "India",
    "Indore":                               "India",
    "Pune":                                 "India",
    "Rajkot":                               "India",
    "Vadodara":                             "India",
    "Cuttack":                              "India",
    "Visakhapatnam":                        "India",
    "Guwahati":                             "India",
    "Ranchi":                               "India",
    "Lucknow":                              "India",
    "Dharamsala":                           "India",
    "Raipur":                               "India",
    "Thiruvananthapuram":                   "India",
    "Kochi":                                "India",
    "Jamshedpur":                           "India",
    "Gwalior":                              "India",
    "Chandigarh":                           "India",
    "Faridabad":                            "India",
    "Dehradun":                             "India",
    "Greater Noida":                        "India",
    "Vijayawada":                           "India",
    "Patna":                                "India",
    "Amritsar":                             "India",
    "Jodhpur":                              "India",
    "Srinagar":                             "India",
    "Jalandhar":                            "India",
    "Margao":                               "India",
    "Bogra":                                "India",

    # ── AUSTRALIA ─────────────────────────────────────────────────────────
    "Melbourne Cricket Ground":             "Australia",
    "Sydney Cricket Ground":                "Australia",
    "The Gabba":                            "Australia",
    "Adelaide Oval":                        "Australia",
    "WACA Ground":                          "Australia",
    "Perth Stadium":                        "Australia",
    "Optus Stadium":                        "Australia",
    "Bellerive Oval":                       "Australia",
    "Manuka Oval":                          "Australia",
    "Cazalys Stadium":                      "Australia",
    "Melbourne (Docklands)":                "Australia",
    "W.A.C.A":                              "Australia",
    "W.A.C.A.":                             "Australia",
    "Melbourne":                            "Australia",
    "Sydney":                               "Australia",
    "Brisbane":                             "Australia",
    "Perth":                                "Australia",
    "Adelaide":                             "Australia",
    "Hobart":                               "Australia",
    "Canberra":                             "Australia",
    "Cairns":                               "Australia",
    "Darwin":                               "Australia",
    "Townsville":                           "Australia",
    "Geelong":                              "Australia",
    "Ballarat":                             "Australia",
    "Albury":                               "Australia",
    "Launceston":                           "Australia",
    "Devonport":                            "Australia",
    "Mackay":                               "Australia",
    "Berri":                                "Australia",
    "Carrara":                              "Australia",     

    # ── ENGLAND ───────────────────────────────────────────────────────────
    "Lord's":                               "England",
    "The Oval":                             "England",
    "Headingley":                           "England",
    "Edgbaston":                            "England",
    "Old Trafford":                         "England",
    "Trent Bridge":                         "England",
    "Kia Oval":                             "England",
    "Emirates Old Trafford":                "England",
    "Sophia Gardens":                       "England",
    "Riverside Ground":                     "England",
    "Rose Bowl":                            "England",
    "Ageas Bowl":                           "England",
    "Cardiff":                              "England",
    "Chester-le-Street":                    "England",
    "Southampton":                          "England",
    "Bristol":                              "England",
    "Leeds":                                "England",
    "Birmingham":                           "England",
    "Nottingham":                           "England",
    "Leicester":                            "England",
    "Derby":                                "England",
    "Taunton":                              "England",
    "Chelmsford":                           "England",
    "Scarborough":                          "England",
    "Northampton":                          "England",
    "Swansea":                              "England",
    "Worcester":                            "England",
    "Hove":                                 "England",
    "Tunbridge Wells":                      "England",
    "Sheffield":                            "England",
    "Durham":                               "England",
    "Manchester":                           "England",

    # ── PAKISTAN ──────────────────────────────────────────────────────────
    "National Stadium":                     "Pakistan",
    "Gaddafi Stadium":                      "Pakistan",
    "Iqbal Stadium":                        "Pakistan",
    "Rawalpindi Cricket Stadium":           "Pakistan",
    "Arbab Niaz Stadium":                   "Pakistan",
    "Multan Cricket Stadium":               "Pakistan",
    "Jinnah Stadium":                       "Pakistan",
    "Karachi":                              "Pakistan",
    "Lahore":                               "Pakistan",
    "Faisalabad":                           "Pakistan",
    "Rawalpindi":                           "Pakistan",
    "Peshawar":                             "Pakistan",
    "Multan":                               "Pakistan",
    "Hyderabad (Sind)":                     "Pakistan",
    "Sialkot":                              "Pakistan",
    "Gujranwala":                           "Pakistan",
    "Quetta":                               "Pakistan",
    "Sahiwal":                              "Pakistan",
    "Sargodha":                             "Pakistan",
    "Sheikhupura":                          "Pakistan",
    "Bahawalpur":                           "Pakistan",

    # ── SOUTH AFRICA ──────────────────────────────────────────────────────
    "Newlands":                             "South Africa",
    "SuperSport Park":                      "South Africa",
    "Wanderers Stadium":                    "South Africa",
    "The Wanderers Stadium":                "South Africa",
    "St George's Park":                     "South Africa",
    "Kingsmead":                            "South Africa",
    "Boland Park":                          "South Africa",
    "Buffalo Park":                         "South Africa",
    "Diamond Oval":                         "South Africa",
    "Mangaung Oval":                        "South Africa",
    "Senwes Park":                          "South Africa",
    "De Beers Diamond Oval":                "South Africa",
    "Cape Town":                            "South Africa",
    "Johannesburg":                         "South Africa",
    "Durban":                               "South Africa",
    "Gqeberha":                             "South Africa",
    "Port Elizabeth":                       "South Africa",
    "Pretoria":                             "South Africa",
    "Centurion":                            "South Africa",
    "Bloemfontein":                         "South Africa",
    "Paarl":                                "South Africa",
    "East London":                          "South Africa",
    "Potchefstroom":                        "South Africa",
    "Kimberley":                            "South Africa",
    "Benoni":                               "South Africa",
    "Pietermaritzburg":                     "South Africa",
    "St George's":                          "South Africa",

    # ── NEW ZEALAND ───────────────────────────────────────────────────────
    "Eden Park":                            "New Zealand",
    "Basin Reserve":                        "New Zealand",
    "Hagley Oval":                          "New Zealand",
    "Seddon Park":                          "New Zealand",
    "McLean Park":                          "New Zealand",
    "University of Otago Oval":             "New Zealand",
    "Saxton Oval":                          "New Zealand",
    "Bay Oval":                             "New Zealand",
    "Westpac Stadium":                      "New Zealand",
    "Auckland":                             "New Zealand",
    "Wellington":                           "New Zealand",
    "Christchurch":                         "New Zealand",
    "Hamilton":                             "New Zealand",
    "Napier":                               "New Zealand",
    "Dunedin":                              "New Zealand",
    "Nelson":                               "New Zealand",
    "Mount Maunganui":                      "New Zealand",
    "Queenstown":                           "New Zealand",
    "New Plymouth":                         "New Zealand",
    "Whangarei":                            "New Zealand",
    "Taupo":                                "New Zealand",
    "Canterbury":                           "New Zealand",

    # ── SRI LANKA ─────────────────────────────────────────────────────────
    "Sinhalese Sports Club Ground":         "Sri Lanka",
    "R Premadasa Stadium":                  "Sri Lanka",
    "Pallekele International Cricket Stadium": "Sri Lanka",
    "Galle International Stadium":          "Sri Lanka",
    "Rangiri Dambulla International Stadium": "Sri Lanka",
    "P Sara Oval":                          "Sri Lanka",
    "Colombo (SSC)":                        "Sri Lanka",
    "Colombo (RPS)":                        "Sri Lanka",
    "Colombo (PSO)":                        "Sri Lanka",
    "Colombo (NCC)":                        "Sri Lanka",
    "Colombo (BRC)":                        "Sri Lanka",
    "Colombo (PSS)":                        "Sri Lanka",
    "Colombo (CCC)":                        "Sri Lanka",
    "Galle":                                "Sri Lanka",
    "Kandy":                                "Sri Lanka",
    "Dambulla":                             "Sri Lanka",
    "Hambantota":                           "Sri Lanka",
    "Pallekele":                            "Sri Lanka",
    "Moratuwa":                             "Sri Lanka",

    # ── WEST INDIES ───────────────────────────────────────────────────────
    # All physically located in the Caribbean
    "Kensington Oval":                      "West Indies",
    "Queen's Park Oval":                    "West Indies",
    "Sabina Park":                          "West Indies",
    "Sir Vivian Richards Stadium":          "West Indies",
    "Bourda":                               "West Indies",
    "Providence Stadium":                   "West Indies",
    "National Cricket Stadium":             "West Indies",
    "Windsor Park":                         "West Indies",
    "Warner Park":                          "West Indies",
    "Arnos Vale Ground":                    "West Indies",
    "Beausejour Stadium":                   "West Indies",
    "Daren Sammy National Cricket Stadium": "West Indies",
    "Brian Lara Cricket Academy":           "West Indies",
    "Coolidge Cricket Ground":              "West Indies",
    "Coolidge":                             "West Indies",
    "Central Broward Regional Park":        "USA",
    "Bridgetown":                           "West Indies",
    "Port of Spain":                        "West Indies",
    "Kingston":                             "West Indies",
    "Georgetown":                           "West Indies",
    "North Sound":                          "West Indies",
    "Roseau":                               "West Indies",
    "Gros Islet":                           "West Indies",
    "Basseterre":                           "West Indies",
    "Kingstown":                            "West Indies",
    "St John's":                            "West Indies",
    "Tarouba":                              "West Indies",
    "Castries":                             "West Indies",
    "Providence":   "West Indies",   # Providence Stadium, Guyana
    "Albion":       "West Indies",   # Albion Sports Complex, Berbice, Guyana


    # ── BANGLADESH ────────────────────────────────────────────────────────
    "Shere Bangla National Stadium":        "Bangladesh",
    "Zahur Ahmed Chowdhury Stadium":        "Bangladesh",
    "Khan Shaheb Osman Ali Stadium":        "Bangladesh",
    "Sylhet International Cricket Stadium": "Bangladesh",
    "MA Aziz Stadium":                      "Bangladesh",
    "Bangladesh Krira Shikkha Protisthan":  "Bangladesh",
    "Dhaka":                                "Bangladesh",
    "Mirpur":                               "Bangladesh",
    "Chattogram":                           "Bangladesh",
    "Sylhet":                               "Bangladesh",
    "Fatullah":                             "Bangladesh",
    "Khulna":                               "Bangladesh",
    "Rajshahi":                             "Bangladesh",
    "Bogra":                                "Bangladesh",

    # ── ZIMBABWE ──────────────────────────────────────────────────────────
    "Harare Sports Club":                   "Zimbabwe",
    "Queens Sports Club":                   "Zimbabwe",
    "Bulawayo Athletic Club":               "Zimbabwe",
    "Harare":                               "Zimbabwe",
    "Bulawayo":                             "Zimbabwe",
    "Mutare":                               "Zimbabwe",
    "Kwekwe":                               "Zimbabwe",

    # ── AFGHANISTAN ───────────────────────────────────────────────────────
    "Amini HP Cricket Ground":              "Afghanistan",
    "Kabul":                                "Afghanistan",
    "Kandahar":                             "Afghanistan",

    # ── IRELAND ───────────────────────────────────────────────────────────
    "Clontarf Cricket Club Ground":         "Ireland",
    "Malahide Cricket Club Ground":         "Ireland",
    "The Village":                          "Ireland",
    "Stormont":                             "Ireland",
    "Dublin (Malahide)":                    "Ireland",
    "Dublin":                               "Ireland",
    "Belfast":                              "Ireland",
    "Bready":                               "Ireland",

    # ── SCOTLAND ──────────────────────────────────────────────────────────
    "The Grange Club":                      "Scotland",
    "Forthill":                             "Scotland",
    "Edinburgh":                            "Scotland",
    "Edinburgh (Golden)":                   "Scotland",
    "Aberdeen":                             "Scotland",
    "Ayr":                                  "Scotland",
    "Glasgow":                              "Scotland",

    # ── NETHERLANDS ───────────────────────────────────────────────────────
    "VRA Ground":                           "Netherlands",
    "Amstelveen":                           "Netherlands",
    "Rotterdam":                            "Netherlands",
    "Utrecht":                              "Netherlands",
    "Deventer":                             "Netherlands",
    "The Hague":                            "Netherlands",

    # ── KENYA ─────────────────────────────────────────────────────────────
    "Gymkhana Club Ground":                 "Kenya",
    "Nairobi (Gym)":                        "Kenya",
    "Nairobi (Aga)":                        "Kenya",
    "Nairobi (Jaff)":                       "Kenya",
    "Nairobi (Club)":                       "Kenya",
    "Nairobi (Ruaraka)":                    "Kenya",
    "Nairobi":                              "Kenya",
    "Mombasa":                              "Kenya",

    # ── CANADA ────────────────────────────────────────────────────────────
    "Maple Leaf North-West Ground":         "Canada",
    "King City (NW)":                       "Canada",
    "Toronto":                              "Canada",

    # ── USA ───────────────────────────────────────────────────────────────
    "Lauderhill":                           "USA",
    "New York":                             "USA",
    "Dallas":                               "USA",
    "Prairie View":                         "USA",
    "Central Broward Regional Park":        "USA",

    # ── UAE ───────────────────────────────────────────────────────────────
    # Physical country: UAE — regardless of which team uses them
    "Dubai (DICS)":                         "UAE",
    "ICCA Dubai":                           "UAE",
    "ICCA 2 Dubai":                         "UAE",
    "Sharjah Cricket Stadium":              "UAE",
    "Sharjah":                              "UAE",
    "Sheikh Zayed Stadium":                 "UAE",
    "Abu Dhabi":                            "UAE",
    "Dubai":                                "UAE",
    "Tolerance Oval":                       "UAE",

    # ── OMAN ──────────────────────────────────────────────────────────────
    "Al Amerat":                            "Oman",
    "Oman Cricket Academy Ground":          "Oman",

    # ── NAMIBIA ───────────────────────────────────────────────────────────
    "Windhoek":                             "Namibia",

    # ── SINGAPORE ─────────────────────────────────────────────────────────
    "Singapore":                            "Singapore",

    # ── MALAYSIA ──────────────────────────────────────────────────────────
    "Kuala Lumpur":                         "Malaysia",

    # ── HONG KONG ─────────────────────────────────────────────────────────
    "Mong Kok":                             "Hong Kong",

    # ── CHINA ─────────────────────────────────────────────────────────────
    "Hangzhou":                             "China",

    # ── TANZANIA ──────────────────────────────────────────────────────────
    "Dar es Salaam":                        "Tanzania",

    # ── MOROCCO ───────────────────────────────────────────────────────────
    "Tangier":                              "Morocco",

    # ── THAILAND ──────────────────────────────────────────────────────────
    "Bangkok":                              "Thailand",

    # ── DOHA ──────────────────────────────────────────────────────────────
    "Doha":                                 "Qatar",
}


def get_match_country(ground: str) -> str:
    """
    Returns the physical country a ground is located in.
    Pure lookup — no inference, no era logic.

    Args:
        ground: ground name string from Statsguru

    Returns:
        Country name string or 'Unknown'
    """
    if not isinstance(ground, str):
        return "Unknown"

    ground_stripped = ground.strip()

    # Direct lookup first — exact match
    if ground_stripped in VENUE_TO_COUNTRY:
        return VENUE_TO_COUNTRY[ground_stripped]

    # Case-insensitive fallback
    ground_lower = ground_stripped.lower()
    for known_venue, country in VENUE_TO_COUNTRY.items():
        if known_venue.lower() == ground_lower:
            return country

    # Partial match last resort
    for known_venue, country in VENUE_TO_COUNTRY.items():
        if known_venue.lower() in ground_lower:
            return country

    return "Unknown"


def encode_match_country(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds match_country column to innings DataFrame.
    Pure venue-to-country mapping — no home/away logic.
    The existing venue_type column (scraped from Statsguru)
    already handles home/away classification correctly.
    """
    df = df.copy()
    df["match_country"] = df["ground"].apply(get_match_country)
    return df


def validate_venue_coverage(df: pd.DataFrame,
                              fmt_name: str) -> pd.DataFrame:
    """
    Checks mapping coverage and returns unknown grounds
    so they can be added to VENUE_TO_COUNTRY.
    """
    unique_grounds = df["ground"].dropna().unique()
    results = []

    for ground in unique_grounds:
        country = get_match_country(str(ground))
        match_count = len(df[df["ground"] == ground])
        results.append({
            "ground":       ground,
            "match_country": country,
            "match_count":  match_count,
            "mapped":       country != "Unknown",
        })

    results_df = pd.DataFrame(results).sort_values(
        "match_count", ascending=False
    )

    total   = len(unique_grounds)
    mapped  = results_df["mapped"].sum()
    coverage = mapped / total

    print(f"\n{fmt_name.upper()} venue coverage: {coverage:.1%} "
          f"({mapped}/{total} grounds mapped)")

    unknown_df = results_df[~results_df["mapped"]].sort_values(
        "match_count", ascending=False
    )

    if len(unknown_df) > 0:
        print(f"\nUnmapped grounds ({len(unknown_df)}):")
        print(unknown_df[["ground", "match_count"]].to_string())

    return unknown_df

def main():
    for fmt_name in ["test", "odi", "t20i"]:
        path = f"data/innings_profiles/all_players_{fmt_name}.csv"
        df = pd.read_csv(path, dtype={"player_id": str})
        df["start_date"] = pd.to_datetime(df["start_date"], errors="coerce")
        
        print(f"\nValidating venue coverage for {fmt_name.upper()}...")
        unknown_venues = validate_venue_coverage(df, fmt_name)
        if len(unknown_venues) > 0:
            print(f"\nPlease review the above unmapped venues and add them "
                  f"to VENUE_TO_COUNTRY in config_venues.py if possible.")
        else:
            print("All venues mapped successfully!")

if __name__ == "__main__":
    main()