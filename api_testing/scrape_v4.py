import requests
from bs4 import BeautifulSoup
import pandas as pd
import re
import time

def scrape_player_innings_view(player_id: str, fmt_class: str,
                                extra_params: dict = None) -> pd.DataFrame:
    """
    Generic Statsguru innings view scraper for a single player.
    extra_params adds filters like result=1, home_or_away=1 etc.
    """
    base = f"https://stats.espncricinfo.com/ci/engine/player/{player_id}.html"
    
    param_parts = [
        f"class={fmt_class}",
        "template=results",
        "type=batting",
        "view=innings",
    ]
    
    if extra_params:
        for k, v in extra_params.items():
            param_parts.append(f"{k}={v}")
    
    url = f"{base}?{';'.join(param_parts)}"
    
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        )
    }
    
    all_rows = []
    page = 1
    
    while True:
        paged_url = f"{url};page={page}"
        response = requests.get(paged_url, headers=headers, timeout=15)
        soup = BeautifulSoup(response.content, "lxml")
        
        data_table = None
        for table in soup.find_all("table", class_="engineTable"):
            if table.find("a", href=re.compile(r"Matches|match")):
                data_table = table
                break
        if not data_table:
            for table in soup.find_all("table", class_="engineTable"):
                rows_in_table = table.find_all("tr")
                if len(rows_in_table) > 3:
                    data_table = table
                    break
        
        if not data_table:
            break
        
        # Extract column headers on first page
        if page == 1:
            header_row = data_table.find("tr", class_=re.compile(r"head"))
            if header_row:
                col_names = [td.get_text(strip=True) 
                            for td in header_row.find_all("td")]
        
        page_rows = []
        for tr in data_table.find_all("tr"):
            if tr.get("class") and any(
                "head" in c for c in tr.get("class", [])
            ):
                continue
            
            cells = tr.find_all("td")
            if not cells or len(cells) < 5:
                continue
            
            cell_texts = [c.get_text(strip=True) for c in cells]
            if all(v in ("", "-", "\xa0") for v in cell_texts):
                continue
            
            page_rows.append(cell_texts)
        
        all_rows.extend(page_rows)
        
        if len(page_rows) < 50:
            break
        
        page += 1
        time.sleep(0.5)
    
    if not all_rows:
        return pd.DataFrame()
    
    df = pd.DataFrame(all_rows)
    return df


def build_full_innings_profile(player_id: str, fmt_class: str,
                                fmt_name: str) -> pd.DataFrame:
    """
    Pulls all innings views for a player in one format and joins
    them into a single rich feature row per innings.
    """
    print(f"  Building profile for player {player_id} — {fmt_name}")
    
    # ── Pull 1: Full career innings (base) ────────────────────────────────
    print("    Pulling base innings...")
    base_df = scrape_player_innings_view(player_id, fmt_class)
    if base_df.empty:
        print("    No base innings found — skipping")
        return pd.DataFrame()
    
    # Assign column names based on known Statsguru structure
    base_cols = ["runs", "mins", "bf", "4s", "6s", "sr", 
                 "pos", "dismissal", "inns", "opposition", 
                 "ground", "start_date"]
    if len(base_df.columns) == len(base_cols):
        base_df.columns = base_cols
    
    # Clean up
    base_df["player_id"] = player_id
    base_df["format"] = fmt_name
    base_df = base_df[base_df["runs"] != "DNB"].copy()
    base_df["start_date"] = pd.to_datetime(
        base_df["start_date"], errors="coerce"
    )
    
    print(f"    Base innings: {len(base_df)} rows")
    time.sleep(1)
    
    # ── Pull 2: Wins only ─────────────────────────────────────────────────
    print("    Pulling wins...")
    wins_df = scrape_player_innings_view(
        player_id, fmt_class, {"result": "1"}
    )
    win_dates = set()
    if not wins_df.empty:
        # Last column is date in Statsguru innings view
        win_dates = set(wins_df.iloc[:, -1].tolist())
    print(f"    Win innings: {len(win_dates)}")
    time.sleep(1)
    
    # ── Pull 3: Losses only ───────────────────────────────────────────────
    print("    Pulling losses...")
    loss_df = scrape_player_innings_view(
        player_id, fmt_class, {"result": "2"}
    )
    loss_dates = set()
    if not loss_df.empty:
        loss_dates = set(loss_df.iloc[:, -1].tolist())
    print(f"    Loss innings: {len(loss_dates)}")
    time.sleep(1)
    
    # ── Pull 4: Draws (Test only) ─────────────────────────────────────────
    draw_dates = set()
    if fmt_class == "1":
        print("    Pulling draws...")
        draw_df = scrape_player_innings_view(
            player_id, fmt_class, {"result": "3"}
        )
        if not draw_df.empty:
            draw_dates = set(draw_df.iloc[:, -1].tolist())
        print(f"    Draw innings: {len(draw_dates)}")
        time.sleep(1)
    
    # ── Pull 5: Home innings ──────────────────────────────────────────────
    print("    Pulling home innings...")
    home_df = scrape_player_innings_view(
        player_id, fmt_class, {"home_or_away": "1"}
    )
    home_dates = set()
    if not home_df.empty:
        home_dates = set(home_df.iloc[:, -1].tolist())
    print(f"    Home innings: {len(home_dates)}")
    time.sleep(1)
    
    # ── Pull 6: Away innings ──────────────────────────────────────────────
    print("    Pulling away innings...")
    away_df = scrape_player_innings_view(
        player_id, fmt_class, {"home_or_away": "2"}
    )
    away_dates = set()
    if not away_df.empty:
        away_dates = set(away_df.iloc[:, -1].tolist())
    print(f"    Away innings: {len(away_dates)}")
    time.sleep(1)
    
    # ── Join all flags onto base innings ──────────────────────────────────
    def map_result(date_str):
        if date_str in win_dates:  return "W"
        if date_str in loss_dates: return "L"
        if date_str in draw_dates: return "D"
        return "T"  # tied or no result
    
    def map_venue(date_str):
        if date_str in home_dates: return "home"
        if date_str in away_dates: return "away"
        return "neutral"
    
    # Use string date for matching (before converting to datetime)
    raw_base = scrape_player_innings_view(player_id, fmt_class)
    date_col = raw_base.iloc[:, -1]
    
    base_df["match_result"]  = date_col.map(map_result).values
    base_df["venue_type"]    = date_col.map(map_venue).values
    
    return base_df


# ── Test on Root ─────────────────────────────────────────────────────
print("Building full innings profile for Root — Test matches")
print("="*60)

profile = build_full_innings_profile("303669", "1", "test")

if not profile.empty:
    print(f"\nFinal profile shape: {profile.shape}")
    print(f"Columns: {list(profile.columns)}")
    print(f"\nResult distribution:\n{profile['match_result'].value_counts()}")
    print(f"\nVenue distribution:\n{profile['venue_type'].value_counts()}")
    print(f"\nSample rows:")
    print(profile[["start_date", "runs", "opposition", "ground",
                   "match_result", "venue_type"]].head(10).to_string())
    
    profile.to_csv("root_test_full_profile.csv", index=False)
    print("\nSaved root_test_full_profile.csv")