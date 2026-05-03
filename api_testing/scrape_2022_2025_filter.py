from cricguru import player as cg_player
import pandas as pd

p = cg_player.Player(35320)  # Tendulkar

# Test 1: career_summary
print("TEST: career_summary — Test batting")
try:
    result = p.career_summary({'class': '1', 'type': 'batting'})
    print(result)
except Exception as e:
    print(f"ERROR: {e}")

print("\n" + "="*60)

# Test 2: inn_list — this is the innings breakdown
print("TEST: inn_list — Test batting")
try:
    innings = p.inn_list({'class': '1', 'type': 'batting'})
    print(f"Columns: {list(innings.columns)}")
    print(f"Rows: {len(innings)}")
    print(innings.head(5).to_string())
except Exception as e:
    print(f"ERROR: {e}")

print("\n" + "="*60)

# Test 3: career_avg — might give opposition/ground breakdowns
print("TEST: career_avg — Test batting")
try:
    avg = p.career_avg({'class': '1', 'type': 'batting'})
    print(avg)
except Exception as e:
    print(f"ERROR: {e}")

print("\n" + "="*60)

# Test 4: batsman_summary — likely the richest batting summary
print("TEST: batsman_summary — Test")
try:
    bat = p.batsman_summary({'class': '1'})
    print(bat)
except Exception as e:
    print(f"ERROR: {e}")