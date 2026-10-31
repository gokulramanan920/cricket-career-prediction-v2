import pandas as pd
from pathlib import Path

def build_retirement_registry():
    """
    Merges auto_retired, inspect (manually updated), 
    and active CSVs into a single master registry.
    
    Expected columns in each CSV:
      player_id, player_name, format, last_innings, status
    """
    
    dfs = []
    
    for status_file in [
        "data/retirement_auto_retired.csv",
        "data/retirement_inspect.csv",     # your manually updated version
        "data/retirement_active.csv",
    ]:
        if Path(status_file).exists():
            df = pd.read_csv(status_file, dtype={"player_id": str})
            dfs.append(df)
            print(f"Loaded {status_file}: {len(df)} rows")
    
    if not dfs:
        print("No retirement CSVs found")
        return pd.DataFrame()
    
    registry = pd.concat(dfs, ignore_index=True)
    
    # Deduplicate — if a player-format appears in multiple files,
    # keep the most recently manually updated status
    # Priority: inspect (manual) > active > auto_retired
    status_priority = {"inspect": 0, "active": 1, "retired": 2}
    registry["priority"] = registry["status"].map(status_priority)
    registry = (
        registry
        .sort_values("priority")
        .drop_duplicates(subset=["player_id", "format"], keep="first")
        .drop(columns=["priority"])
        .sort_values(["player_id", "format"])
        .reset_index(drop=True)
    )
    
    # Add is_active boolean for DB ingestion later
    registry["is_active"] = registry["status"] == "active"
    
    # Summary
    print(f"\nMaster retirement registry: {len(registry)} player-format pairs")
    print(f"\nStatus breakdown:")
    print(registry["status"].value_counts().to_string())
    print(f"\nBy format:")
    print(registry.groupby(["format", "status"]).size()
          .unstack(fill_value=0).to_string())
    
    # Active players by country
    active = registry[registry["is_active"]]
    print(f"\nActive players by format:")
    print(active["format"].value_counts().to_string())
    
    registry.to_csv(
        "data/master_retirement_registry.csv", index=False
    )
    print(f"\nSaved to data/master_retirement_registry.csv")
    
    return registry


if __name__ == "__main__":
    registry = build_retirement_registry()
    print(registry.head(20).to_string())