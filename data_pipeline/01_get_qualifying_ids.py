# 01_get_qualifying_ids.py
import requests
from bs4 import BeautifulSoup
import pandas as pd
import re
import time
from pathlib import Path
from config import FORMAT_THRESHOLDS, ICC_FULL_MEMBERS, COUNTRY_CODE_MAP

# Always data_pipeline/data/qualifying_ids, whatever the working directory —
# 02_bulk_innings_pull.py reads the master pool from there
QUALIFYING_DIR = Path(__file__).resolve().parent / "data" / "qualifying_ids"

def extract_country_code(cell0_text: str, country_code_map: dict) -> str:
    """
    Extracts ICC full member country code from Statsguru player name cell.
    
    Handles all formats:
      "SR Tendulkar (IND)"         → "IND"
      "KC Sangakkara (Asia/ICC/SL)" → "SL"
      "RT Ponting (AUS/ICC)"        → "AUS"
      "JH Kallis (ICC/SA)"          → "SA"
      "R Dravid (ICC/IND)"          → "IND"
      "EJG Morgan (ENG/IRE)"        → "ENG" (first full member wins)
    """
    # Extract everything inside parentheses
    match = re.search(r'\(([^)]+)\)', cell0_text)
    if not match:
        return None
    
    inner = match.group(1)  # e.g. "Asia/ICC/SL" or "ICC/IND" or "IND"
    
    # Split on / and check each part against known country codes
    parts = [p.strip() for p in inner.split("/")]
    
    # Non-country representative team codes to ignore
    ignore = {"ICC", "Asia", "Afr", "Africa", "World"}
    
    # Find all parts that are valid full member country codes
    valid = [p for p in parts if p in country_code_map and p not in ignore]
    
    if not valid:
        return None
    
    # Return the last valid country code
    # "Asia/ICC/SL" → ["SL"] → "SL"
    # "ICC/IND"     → ["IND"] → "IND"  
    # "AUS/ICC"     → ["AUS"] → "AUS"
    # "ENG/IRE"     → ["ENG", "IRE"] → "IRE" (last)
    # For dual nationals like Morgan (ENG/IRE), taking last gives IRE
    # which is wrong — take FIRST valid code instead for dual nationals
    return valid[0]

def get_qualifying_player_ids(fmt_class: str, min_runs: int) -> pd.DataFrame:
    base = "https://stats.espncricinfo.com/ci/engine/stats/index.html"
    all_rows = []
    page = 1
    done = False

    # Column indices differ by format — detect from header row
    col_indices = None

    while not done:
        query = ";".join([
            f"class={fmt_class}",
            "type=batting",
            "template=results",
            "orderby=runs",
            f"page={page}",
        ])
        url = f"{base}?{query}"
        headers = {"User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        )}

        response = requests.get(url, headers=headers, timeout=15)
        soup = BeautifulSoup(response.content, "lxml")

        data_table = None
        for table in soup.find_all("table", class_="engineTable"):
            if table.find("a", href=re.compile(r"/player/\d+")):
                data_table = table
                break

        if not data_table:
            break

        # Detect column indices from header row on first page
        if col_indices is None:
            header_row = data_table.find("tr", class_=re.compile(r"head"))
            if header_row:
                headers_list = [
                    td.get_text(strip=True).lower()
                    for td in header_row.find_all("td")
                ]
                print(f"  Table headers: {headers_list}")
                try:
                    col_indices = {
                        "inns": headers_list.index("inns"),
                        "no":   headers_list.index("no"),
                        "runs": headers_list.index("runs"),
                        "hs":   headers_list.index("hs"),
                        "ave":  headers_list.index("ave"),
                        "mat":  headers_list.index("mat"),
                        "span": headers_list.index("span"),
                    }
                    print(f"  Detected col indices: {col_indices}")
                except ValueError as e:
                    print(f"  WARNING: could not detect column: {e}")
                    # Fallback to known Test indices
                    col_indices = {
                        "span": 1, "mat": 2, "inns": 3,
                        "no": 4, "runs": 5, "hs": 6, "ave": 7
                    }

        page_rows = []
        for tr in data_table.find_all("tr"):
            cells = tr.find_all("td")
            if not cells:
                continue

            # Skip header rows
            if tr.get("class") and any(
                "head" in c for c in tr.get("class", [])
            ):
                continue

            link = None
            for cell in cells:
                a = cell.find("a", href=re.compile(r"/player/\d+"))
                if a:
                    link = a
                    break
            if not link:
                continue

            player_name = link.get_text(strip=True)
            href = link.get("href", "")
            id_match = re.search(r"/player/(\d+)", href)
            if not id_match:
                continue

            player_id = id_match.group(1)
            cell_texts = [c.get_text(strip=True) for c in cells]

            # Extract country from cell[0] full text
            cell0_text = cell_texts[0]

            try:
                runs_val = int(
                    cell_texts[col_indices["runs"]]
                    .replace(",", "").replace("*", "")
                ) if len(cell_texts) > col_indices["runs"] else 0

                inns_val = int(
                    cell_texts[col_indices["inns"]]
                ) if len(cell_texts) > col_indices["inns"] else 0

            except (ValueError, IndexError):
                continue

            if runs_val < min_runs:
                done = True
                break

            page_rows.append({
                "player_name": player_name,
                "player_id":   player_id,
                "cell0_text":  cell0_text,
                "span": cell_texts[col_indices["span"]] if len(cell_texts) > col_indices["span"] else None,
                "mat":  cell_texts[col_indices["mat"]]  if len(cell_texts) > col_indices["mat"]  else None,
                "inns": inns_val,
                "no":   cell_texts[col_indices["no"]]   if len(cell_texts) > col_indices["no"]   else None,
                "runs": runs_val,
                "hs":   cell_texts[col_indices["hs"]]   if len(cell_texts) > col_indices["hs"]   else None,
                "ave":  cell_texts[col_indices["ave"]]  if len(cell_texts) > col_indices["ave"]  else None,
            })

        print(f"  Page {page}: {len(page_rows)} qualifying players")
        all_rows.extend(page_rows)

        if not done and len(page_rows) < 50:
            done = True

        page += 1
        time.sleep(1)

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)

    # Extract country from cell0_text — "SR Tendulkar(IND)" → "IND"
    df["country_code"] = df["cell0_text"].apply(
        lambda x: extract_country_code(x, COUNTRY_CODE_MAP)
    )
    df["country"]      = df["country_code"].map(COUNTRY_CODE_MAP)
    df = df[df["country"].isin(ICC_FULL_MEMBERS)].copy()
    df = df.drop(columns=["cell0_text"])

    print(f"  After ICC full member filter: {len(df)} players")
    return df


def build_master_player_pool() -> pd.DataFrame:
    """
    Queries all three formats, finds qualifying players per format,
    filters to full member nations, and builds a single master pool
    with per-format qualification flags.
    """
    QUALIFYING_DIR.mkdir(parents=True, exist_ok=True)

    format_dfs = {}

    for fmt_class, config in FORMAT_THRESHOLDS.items():
        fmt_name = config["name"]
        min_runs = config["min_runs"]
        min_innings = config["min_innings"]

        print(f"\nQuerying {fmt_name.upper()} "
              f"(min {min_runs} runs, {min_innings} innings)...")

        df = get_qualifying_player_ids(fmt_class, min_runs)

        if df.empty:
            print(f"  No qualifying players found for {fmt_name.upper()}")
            format_dfs[fmt_class] = pd.DataFrame()
            continue

        # Apply innings threshold filter
        df = df[df["inns"].astype(int) >= min_innings].copy()
        df["format_class"] = fmt_class
        df["format_name"]  = fmt_name

        print(f"  After innings filter ({min_innings}+): {len(df)} players")
        df.to_csv(
            QUALIFYING_DIR / f"qualifying_{fmt_name}_ids.csv",
            index=False
        )
        format_dfs[fmt_class] = df
        time.sleep(2)

    # Build master pool — union of all qualifying player IDs
    all_ids = {}

    for fmt_class, df in format_dfs.items():
        if df.empty:
            continue
        fmt_name = FORMAT_THRESHOLDS[fmt_class]["name"]
        for _, row in df.iterrows():
            pid = str(row["player_id"])
            if pid not in all_ids:
                all_ids[pid] = {
                    "player_id":       pid,
                    "player_name":     row["player_name"],
                    "country":         row["country"],
                    "country_code":    row["country_code"],
                    "qualifies_test":  False,
                    "qualifies_odi":   False,
                    "qualifies_t20i":  False,
                }
            all_ids[pid][f"qualifies_{fmt_name}"] = True

    master_df = pd.DataFrame(list(all_ids.values()))
    if master_df.empty:
        print("Master pool is empty — check country code extraction")
        master_df.to_csv(QUALIFYING_DIR / "master_player_pool.csv", index=False)
        return master_df

    master_df.to_csv(QUALIFYING_DIR / "master_player_pool.csv", index=False)

    print(f"\nMaster pool: {len(master_df)} unique players")
    print(f"  Test only:        "
          f"{len(master_df[master_df['qualifies_test'] & ~master_df['qualifies_odi'] & ~master_df['qualifies_t20i']])}")
    print(f"  ODI only:         "
          f"{len(master_df[~master_df['qualifies_test'] & master_df['qualifies_odi'] & ~master_df['qualifies_t20i']])}")
    print(f"  T20I only:        "
          f"{len(master_df[~master_df['qualifies_test'] & ~master_df['qualifies_odi'] & master_df['qualifies_t20i']])}")
    print(f"  Multi-format:     "
          f"{len(master_df[master_df[['qualifies_test','qualifies_odi','qualifies_t20i']].sum(axis=1) > 1])}")

    return master_df


if __name__ == "__main__":
    master_pool = build_master_player_pool()
    print(master_pool.head(10).to_string())