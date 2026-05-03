from cricdata import CricinfoClient
import pandas as pd
import json

ci = CricinfoClient()

# ── Test 1: Player search ──────────────────────────────────────────────────
print("=" * 60)
print("TEST 1: Player search")
print("=" * 60)

results = ci.search_players("Sachin Tendulkar")
print(f"Results found: {len(results)}")
for r in results[:3]:
    print(f"  {r}")

tendulkar_id = results[0]["id"]
print(f"\nTendulkar ID: {tendulkar_id}")

# ── Test 2: Player bio ─────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TEST 2: Player bio")
print("=" * 60)

bio = ci.player_bio(tendulkar_id)
print(json.dumps(bio, indent=2, default=str))

# ── Test 3: Career stats summary ──────────────────────────────────────────
print("\n" + "=" * 60)
print("TEST 3: Career stats — Test batting")
print("=" * 60)

stats = ci.player_career_stats(tendulkar_id, fmt="test", stat_type="batting")
print("Summary:", stats.get("summary"))
print("\nBreakdowns (first 3):")
for row in stats.get("breakdowns", [])[:3]:
    print(f"  {row}")

# ── Test 4: Full innings list — the critical one ───────────────────────────
print("\n" + "=" * 60)
print("TEST 4: Full innings list — Test batting")
print("=" * 60)

innings_data = ci.player_innings(tendulkar_id, fmt="test", stat_type="batting")
innings_list = innings_data.get("innings", [])
print(f"Total innings returned: {len(innings_list)}")

if innings_list:
    print("\nFirst 3 innings:")
    for inn in innings_list[:3]:
        print(f"  {inn}")
    print("\nLast 3 innings:")
    for inn in innings_list[-3:]:
        print(f"  {inn}")

    # Convert to DataFrame to inspect structure
    df = pd.DataFrame(innings_list)
    print(f"\nColumns: {list(df.columns)}")
    print(f"\nDate range: {df['date'].min()} → {df['date'].max()}")
    print(f"\nSample rows:")
    print(df.head(5).to_string())

# ── Test 5: Opposition filter ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("TEST 5: Innings vs Australia only")
print("=" * 60)

aus_innings = ci.player_innings(
    tendulkar_id,
    fmt="test",
    stat_type="batting",
    filters={"opposition": 2}  # Australia team ID
)
aus_list = aus_innings.get("innings", [])
print(f"Innings vs Australia: {len(aus_list)}")
if aus_list:
    df_aus = pd.DataFrame(aus_list)
    print(df_aus.head(3).to_string())

# ── Test 6: ODI innings ───────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TEST 6: ODI innings")
print("=" * 60)

odi_data = ci.player_innings(tendulkar_id, fmt="odi", stat_type="batting")
odi_list = odi_data.get("innings", [])
print(f"ODI innings returned: {len(odi_list)}")
if odi_list:
    df_odi = pd.DataFrame(odi_list)
    print(f"Columns: {list(df_odi.columns)}")
    print(f"Date range: {df_odi['date'].min()} → {df_odi['date'].max()}")

# ── Test 7: Active player — Virat Kohli ───────────────────────────────────
print("\n" + "=" * 60)
print("TEST 7: Active player — Virat Kohli")
print("=" * 60)

kohli_results = ci.search_players("Virat Kohli")
kohli_id = kohli_results[0]["id"]
print(f"Kohli ID: {kohli_id}")

kohli_innings = ci.player_innings(kohli_id, fmt="test", stat_type="batting")
kohli_list = kohli_innings.get("innings", [])
print(f"Kohli Test innings: {len(kohli_list)}")
if kohli_list:
    df_kohli = pd.DataFrame(kohli_list)
    print(f"Date range: {df_kohli['date'].min()} → {df_kohli['date'].max()}")
    print(df_kohli.tail(3).to_string())