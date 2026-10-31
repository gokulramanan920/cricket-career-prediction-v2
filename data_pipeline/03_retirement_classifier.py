import pandas as pd
from datetime import datetime, timedelta

def classify_retirement_status(player_id: str, 
                                fmt_name: str,
                                innings_df: pd.DataFrame) -> str:
    """
    Returns retirement status for a player in a specific format.
    
    'retired'          → last innings before 2020
    'inspect'          → last innings 2020 to 12 months ago
    'active'           → last innings within past 12 months
    """
    player_innings = innings_df[
        (innings_df["player_id"] == player_id) &
        (innings_df["format"] == fmt_name) &
        (innings_df["did_not_bat"] == 0)
    ].copy()
    
    if player_innings.empty:
        return "no_data"
    
    last_innings_date = pd.to_datetime(
        player_innings["start_date"]
    ).max()
    
    cutoff_retired = pd.Timestamp("2020-01-01")
    cutoff_inspect = datetime.now() - timedelta(days=365)
    
    if last_innings_date < cutoff_retired:
        return "retired"
    elif last_innings_date < cutoff_inspect:
        return "inspect"
    else:
        return "active"


def build_retirement_report(innings_dir: str = "data/innings_profiles"):
    """
    Runs retirement classification across all players and formats.
    Produces three CSVs: retired, inspect, active.
    """
    results = []
    
    for fmt_name in ["test", "odi", "t20i"]:
        path = f"{innings_dir}/all_players_{fmt_name}.csv"
        df = pd.read_csv(path, dtype={"player_id": str})
        df["start_date"] = pd.to_datetime(df["start_date"], errors="coerce")
        
        for player_id in df["player_id"].unique():
            player_name = df[
                df["player_id"] == player_id
            ]["player_name"].iloc[0] if "player_name" in df.columns else player_id
            
            status = classify_retirement_status(player_id, fmt_name, df)
            
            last_date = df[
                (df["player_id"] == player_id) &
                (df["did_not_bat"] == 0)
            ]["start_date"].max()
            
            results.append({
                "player_id":   player_id,
                "player_name": player_name,
                "format":      fmt_name,
                "last_innings": last_date,
                "status":      status,
            })
    
    report_df = pd.DataFrame(results)
    
    # Split into three output files
    report_df[report_df["status"] == "retired"].to_csv(
        "data/retirement_auto_retired.csv", index=False
    )
    report_df[report_df["status"] == "inspect"].to_csv(
        "data/retirement_inspect.csv", index=False
    )
    report_df[report_df["status"] == "active"].to_csv(
        "data/retirement_active.csv", index=False
    )
    
    print(f"Auto-retired: {(report_df['status']=='retired').sum()}")
    print(f"Needs inspection: {(report_df['status']=='inspect').sum()}")
    print(f"Active: {(report_df['status']=='active').sum()}")
    
    return report_df


if __name__ == "__main__":
    build_retirement_report()