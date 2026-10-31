# 02_target_distributions.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exploratory_data_analysis.data_prep import load_enriched

os.makedirs("exploratory_data_analysis/charts", exist_ok=True)

# ── Load all three formats ────────────────────────────────────────────────
dfs = {
    fmt: load_enriched(fmt)
    for fmt in ["test", "odi", "t20i"]
}

print(dfs["test"].columns.tolist())


# Work only on batted innings for target analysis
batted = {
    fmt: df[df["did_not_bat"] == 0].copy()
    for fmt, df in dfs.items()
}

# ── Section 1: Individual innings runs distribution ───────────────────────
# This is the raw scoring distribution — highly right-skewed
# Understanding this tells us about the noise in our target

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Individual Innings Runs Distribution by Format", 
             fontsize=14, fontweight="bold")

for idx, (fmt, df) in enumerate(batted.items()):
    ax   = axes[idx]
    runs = df["runs_clean"].dropna()

    sns.histplot(runs, bins=50, kde=True, ax=ax, 
                 color=["#1f77b4", "#ff7f0e", "#2ca02c"][idx],
                 alpha=0.7)

    skew = stats.skew(runs)
    kurt = stats.kurtosis(runs)
    mean = runs.mean()
    med  = runs.median()

    ax.axvline(mean, color="red",    linestyle="--", 
               linewidth=1.5, label=f"Mean: {mean:.1f}")
    ax.axvline(med,  color="orange", linestyle="--", 
               linewidth=1.5, label=f"Median: {med:.1f}")

    ax.set_title(f"{fmt.upper()}")
    ax.set_xlabel("Runs Scored")
    ax.set_ylabel("Frequency")
    ax.legend(fontsize=9)
    ax.text(0.98, 0.95,
            f"Skew: {skew:.2f}\nKurt: {kurt:.2f}\nN: {len(runs):,}",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=9, bbox=dict(boxstyle="round", alpha=0.1))

plt.tight_layout()
plt.savefig("exploratory_data_analysis/charts/01_innings_runs_distribution.png",
            dpi=150, bbox_inches="tight")
plt.show()
print("Saved: 01_innings_runs_distribution.png")


# ── Section 2: 20-innings rolling average (target proxy) ─────────────────
# This is closest to what our model predicts — much more normal than raw innings

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("20-Innings Rolling Average Distribution (Target Variable Proxy)",
             fontsize=14, fontweight="bold")

for col_idx, (fmt, df) in enumerate(batted.items()):

    # Use pre-computed corrected rolling average from feature_fixes
    # Already uses correct cricket avg formula (runs / dismissals)
    # and shift(1) leakage prevention
    rolling = df["rolling_avg_last_20"].dropna().reset_index(drop=True)

    # Row 1: Raw rolling average
    ax1 = axes[0, col_idx]
    sns.kdeplot(rolling, ax=ax1, fill=True,
                color=["#1f77b4", "#ff7f0e", "#2ca02c"][col_idx])
    skew = stats.skew(rolling)
    ax1.axvline(rolling.mean(),   color="red",    linestyle="--",
                label=f"Mean: {rolling.mean():.1f}")
    ax1.axvline(rolling.median(), color="orange", linestyle="--",
                label=f"Median: {rolling.median():.1f}")
    ax1.set_title(f"{fmt.upper()} — Corrected 20-Inn Rolling Avg")
    ax1.set_xlabel("Rolling Average (Cricket Formula)")
    ax1.legend(fontsize=9)
    ax1.text(0.98, 0.95, f"Skew: {skew:.2f}",
             transform=ax1.transAxes, ha="right", va="top", fontsize=9,
             bbox=dict(boxstyle="round", alpha=0.1))

    # Row 2: Log-transformed
    ax2 = axes[1, col_idx]
    log_rolling = np.log1p(rolling)
    sns.kdeplot(log_rolling, ax=ax2, fill=True,
                color=["#1f77b4", "#ff7f0e", "#2ca02c"][col_idx],
                alpha=0.7)
    skew_log = stats.skew(log_rolling)
    ax2.set_title(f"{fmt.upper()} — Log-Transformed")
    ax2.set_xlabel("log(1 + Rolling Average)")
    ax2.text(0.98, 0.95, f"Skew: {skew_log:.2f}",
             transform=ax2.transAxes, ha="right", va="top", fontsize=9,
             bbox=dict(boxstyle="round", alpha=0.1))

plt.tight_layout()
plt.savefig("exploratory_data_analysis/charts/02_rolling_avg_distribution.png",
            dpi=150, bbox_inches="tight")
plt.show()
print("Saved: 02_rolling_avg_distribution.png")

# ── Section 2.5: Strike rate distribution ────────────────────────────────
# Strike rate = (runs / balls faced) * 100
# More relevant for ODI and T20I than Test
# Test SR is situational — expect higher variance and lower mean

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Strike Rate Distribution by Format",
             fontsize=14, fontweight="bold")

for col_idx, (fmt, df) in enumerate(batted.items()):

    # Use the sr column scraped directly from Statsguru
    # Filter out DNB and implausible values (sr > 500 is data error)
    sr = (
        df["sr"]
        .dropna()
        .pipe(lambda x: x[(x > 0) & (x < 500)])
    )

    # 20-innings rolling strike rate
    rolling_sr = (
        df.sort_values(["player_id", "career_innings_num"])
          .groupby("player_id")["sr"]
          .apply(lambda x:
                 x[(x > 0) & (x < 500)]
                 .rolling(20, min_periods=20)
                 .mean())
          .dropna()
          .reset_index(drop=True)
    )

    # Row 1: Raw SR distribution
    ax1 = axes[0, col_idx]
    sns.histplot(sr, bins=50, kde=True, ax=ax1,
                 color=["#9467bd", "#8c564b", "#e377c2"][col_idx],
                 alpha=0.7)
    skew_sr = stats.skew(sr)
    ax1.axvline(sr.mean(),   color="red",    linestyle="--",
                linewidth=1.5, label=f"Mean: {sr.mean():.1f}")
    ax1.axvline(sr.median(), color="orange", linestyle="--",
                linewidth=1.5, label=f"Median: {sr.median():.1f}")
    ax1.set_title(f"{fmt.upper()} — Individual Innings SR")
    ax1.set_xlabel("Strike Rate")
    ax1.set_ylabel("Frequency")
    ax1.legend(fontsize=9)
    ax1.text(0.98, 0.95,
             f"Skew: {skew_sr:.2f}\nN: {len(sr):,}",
             transform=ax1.transAxes, ha="right", va="top", fontsize=9,
             bbox=dict(boxstyle="round", alpha=0.1))

    # Row 2: 20-innings rolling SR (target proxy)
    ax2 = axes[1, col_idx]
    sns.kdeplot(rolling_sr, ax=ax2, fill=True,
                color=["#9467bd", "#8c564b", "#e377c2"][col_idx],
                alpha=0.7)
    skew_roll = stats.skew(rolling_sr)
    ax2.axvline(rolling_sr.mean(),   color="red",    linestyle="--",
                linewidth=1.5, label=f"Mean: {rolling_sr.mean():.1f}")
    ax2.axvline(rolling_sr.median(), color="orange", linestyle="--",
                linewidth=1.5, label=f"Median: {rolling_sr.median():.1f}")
    ax2.set_title(f"{fmt.upper()} — 20-Inn Rolling SR")
    ax2.set_xlabel("Rolling Strike Rate")
    ax2.legend(fontsize=9)
    ax2.text(0.98, 0.95,
             f"Skew: {skew_roll:.2f}",
             transform=ax2.transAxes, ha="right", va="top", fontsize=9,
             bbox=dict(boxstyle="round", alpha=0.1))

plt.tight_layout()
plt.savefig(
    "exploratory_data_analysis/charts/02b_strike_rate_distribution.png",
    dpi=150, bbox_inches="tight"
)
plt.show()
print("Saved: 02b_strike_rate_distribution.png")


# ── Strike rate summary statistics ───────────────────────────────────────
print("\nSTRIKE RATE SUMMARY STATISTICS")
print("="*60)

for fmt, df in batted.items():
    sr = df["sr"].dropna()
    sr = sr[(sr > 0) & (sr < 500)]
    print(f"\n{fmt.upper()} — Strike Rate:")
    print(f"  N:          {len(sr):,}")
    print(f"  Mean:       {sr.mean():.2f}")
    print(f"  Median:     {sr.median():.2f}")
    print(f"  Std:        {sr.std():.2f}")
    print(f"  Skew:       {stats.skew(sr):.3f}")
    print(f"  Min:        {sr.min():.1f}")
    print(f"  Max:        {sr.max():.1f}")

    log_skew = stats.skew(np.log1p(sr))
    print(f"  Log skew:   {log_skew:.3f}")
    if abs(log_skew) < abs(stats.skew(sr)) * 0.5:
        print(f"  → Log transform RECOMMENDED")
    else:
        print(f"  → Log transform marginal benefit")


# ── Section 3: Count target distributions (hundreds and fifties) ──────────

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Century and Half-Century Counts per 20-Innings Window",
             fontsize=14, fontweight="bold")

for col_idx, (fmt, df) in enumerate(batted.items()):

    # Compute hundreds and fifties per 20-innings window
    # rolling sum of binary flags
    hundreds_rolling = (
        df.sort_values(["player_id", "career_innings_num"])
          .groupby("player_id")["runs_clean"]
          .apply(lambda x: (x >= 100).rolling(20, min_periods=20).sum())
          .dropna()
          .reset_index(drop=True)
          .astype(int)
    )

    fifties_rolling = (
        df.sort_values(["player_id", "career_innings_num"])
          .groupby("player_id")["runs_clean"]
          .apply(lambda x:
                 ((x >= 50) & (x < 100)).rolling(20, min_periods=20).sum())
          .dropna()
          .reset_index(drop=True)
          .astype(int)
    )

    # Hundreds distribution
    ax1 = axes[0, col_idx]
    hundreds_counts = hundreds_rolling.value_counts().sort_index()
    ax1.bar(hundreds_counts.index, hundreds_counts.values,
            color=["#1f77b4", "#ff7f0e", "#2ca02c"][col_idx], alpha=0.8)
    zero_pct = (hundreds_rolling == 0).mean() * 100
    ax1.set_title(f"{fmt.upper()} — Hundreds per 20 innings")
    ax1.set_xlabel("Number of Centuries")
    ax1.set_ylabel("Frequency")
    ax1.text(0.98, 0.95, f"Zero rate: {zero_pct:.1f}%\n"
             f"Mean: {hundreds_rolling.mean():.2f}",
             transform=ax1.transAxes, ha="right", va="top", fontsize=9,
             bbox=dict(boxstyle="round", alpha=0.1))

    # Fifties distribution
    ax2 = axes[1, col_idx]
    fifties_counts = fifties_rolling.value_counts().sort_index()
    ax2.bar(fifties_counts.index, fifties_counts.values,
            color=["#1f77b4", "#ff7f0e", "#2ca02c"][col_idx], alpha=0.8)
    zero_pct_50 = (fifties_rolling == 0).mean() * 100
    ax2.set_title(f"{fmt.upper()} — Fifties per 20 innings")
    ax2.set_xlabel("Number of Half-Centuries")
    ax2.set_ylabel("Frequency")
    ax2.text(0.98, 0.95, f"Zero rate: {zero_pct_50:.1f}%\n"
             f"Mean: {fifties_rolling.mean():.2f}",
             transform=ax2.transAxes, ha="right", va="top", fontsize=9,
             bbox=dict(boxstyle="round", alpha=0.1))

plt.tight_layout()
plt.savefig("exploratory_data_analysis/charts/03_count_target_distributions.png",
            dpi=150, bbox_inches="tight")
plt.show()
print("Saved: 03_count_target_distributions.png")


# ── Section 4: Summary statistics table ──────────────────────────────────
print("\n" + "="*60)
print("TARGET VARIABLE SUMMARY STATISTICS")
print("="*60)

for fmt, df in batted.items():
    runs = df["runs_clean"].dropna()
    print(f"\n{fmt.upper()} — Individual Innings Runs:")
    print(f"  N:       {len(runs):,}")
    print(f"  Mean:    {runs.mean():.2f}")
    print(f"  Median:  {runs.median():.2f}")
    print(f"  Std:     {runs.std():.2f}")
    print(f"  Skew:    {stats.skew(runs):.3f}")
    print(f"  Kurt:    {stats.kurtosis(runs):.3f}")
    print(f"  Min:     {runs.min():.0f}")
    print(f"  Max:     {runs.max():.0f}")
    print(f"  % zeros: {(runs == 0).mean()*100:.1f}%")

    # Log transform assessment
    log_skew = stats.skew(np.log1p(runs))
    print(f"\n  Log transform skew: {log_skew:.3f}")
    if abs(log_skew) < abs(stats.skew(runs)) * 0.5:
        print(f"  → Log transform RECOMMENDED (skew reduced by >50%)")
    else:
        print(f"  → Log transform marginal benefit")
