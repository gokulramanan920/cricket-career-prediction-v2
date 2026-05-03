import requests
from bs4 import BeautifulSoup
import pandas as pd
import re
import time

def get_qualifying_player_ids(fmt_class: str, min_runs: int,
                               start_date: str, end_date: str,
                               page_size: int = 50) -> pd.DataFrame:
    
    base = "https://stats.espncricinfo.com/ci/engine/stats/index.html"
    all_rows = []
    page = 1
    done = False

    while not done:
        query = ";".join([
            f"class={fmt_class}",
            "type=batting",
            "template=results",
            "orderby=runs",
            f"spanmin1={start_date}",
            f"spanmax1={end_date}",
            "spanval1=span",
            f"page={page}",
        ])
        url = f"{base}?{query}"

        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            )
        }

        response = requests.get(url, headers=headers, timeout=15)
        soup = BeautifulSoup(response.content, "lxml")

        data_table = None
        for table in soup.find_all("table", class_="engineTable"):
            if table.find("a", href=re.compile(r"/player/\d+")):
                data_table = table
                break

        if not data_table:
            print(f"  Page {page}: no data table — stopping")
            break

        page_rows = []
        for tr in data_table.find_all("tr"):
            cells = tr.find_all("td")
            if not cells:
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

            # Extract runs and check threshold — stop immediately if below
            try:
                runs_raw = cell_texts[5] if len(cell_texts) > 5 else "0"
                runs_val = int(runs_raw.replace(",", "").replace("*", ""))
            except (ValueError, IndexError):
                continue

            if runs_val < min_runs:
                print(f"  Page {page}: hit threshold at {player_name} "
                      f"({runs_val} runs) — stopping")
                done = True
                break

            page_rows.append({
                "player_name": player_name,
                "player_id":   player_id,
                "span":        cell_texts[1] if len(cell_texts) > 1 else None,
                "mat":         cell_texts[2] if len(cell_texts) > 2 else None,
                "inns":        cell_texts[3] if len(cell_texts) > 3 else None,
                "no":          cell_texts[4] if len(cell_texts) > 4 else None,
                "runs":        runs_val,
                "hs":          cell_texts[6] if len(cell_texts) > 6 else None,
                "ave":         cell_texts[7] if len(cell_texts) > 7 else None,
            })

        print(f"  Page {page}: {len(page_rows)} qualifying players")
        all_rows.extend(page_rows)

        # Also stop if last page naturally
        if not done and len(page_rows) < page_size:
            print(f"  Last page reached")
            done = True

        page += 1
        time.sleep(1)

    return pd.DataFrame(all_rows)


# ── Run ───────────────────────────────────────────────────────────────────

format_config = {
    "test":  ("1", 1000),
    "odi":   ("2", 1000),
    "t20i":  ("3", 500),
}

all_qualifiers = {}

for fmt_name, (fmt_class, min_runs) in format_config.items():
    print(f"\n{'='*60}")
    print(f"Querying {fmt_name.upper()} — min {min_runs} runs 2022-2025")
    print("="*60)

    df = get_qualifying_player_ids(
        fmt_class=fmt_class,
        min_runs=min_runs,
        start_date="01+Jan+2022",
        end_date="31+Dec+2025"
    )

    if not df.empty:
        print(f"\nTotal qualifying players: {len(df)}")
        print(df.head(5).to_string())
        df.to_csv(f"qualifying_{fmt_name}_ids.csv", index=False)
        all_qualifiers[fmt_name] = df
    else:
        print("No qualifying players found")

    time.sleep(2)

all_ids = set()
for fmt, df in all_qualifiers.items():
    all_ids.update(df["player_id"].tolist())
print(f"\nTotal unique player IDs across all formats: {len(all_ids)}")