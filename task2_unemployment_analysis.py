# ============================================================
# TASK 2: Unemployment Analysis with Python
# CodeAlpha Data Science Internship
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── 1. Load & Clean ──────────────────────────────────────────
df = pd.read_csv('/home/claude/datasets/Unemployment in India.csv')
df.columns = df.columns.str.strip()
df = df.rename(columns={
    'Estimated Unemployment Rate (%)': 'Unemployment_Rate',
    'Estimated Employed'             : 'Employed',
    'Estimated Labour Participation Rate (%)': 'Labour_Participation',
})
df['Date'] = pd.to_datetime(df['Date'].str.strip(), format='%d-%m-%Y')
df['Month'] = df['Date'].dt.to_period('M')
df['Year']  = df['Date'].dt.year
df['COVID_Period'] = df['Date'].apply(
    lambda d: 'During COVID (2020)' if d.year == 2020 else 'Pre-COVID (2019)')

print("=" * 55)
print("   TASK 2 — UNEMPLOYMENT ANALYSIS WITH PYTHON")
print("=" * 55)
print(f"\n📋 Dataset Shape: {df.shape}")
print(df.describe().round(2)[['Unemployment_Rate','Employed','Labour_Participation']].to_string())

# ── 2. National Monthly Trend ────────────────────────────────
monthly = df.groupby('Month')['Unemployment_Rate'].mean().reset_index()
monthly['Date_dt'] = monthly['Month'].dt.to_timestamp()
covid_start = pd.Timestamp('2020-03-01')

fig, axes = plt.subplots(3, 2, figsize=(16, 14))
fig.suptitle("Task 2 — India Unemployment Analysis", fontsize=16, fontweight='bold')

ax = axes[0, 0]
ax.plot(monthly['Date_dt'], monthly['Unemployment_Rate'],
        color='#1565C0', linewidth=2.5, marker='o', markersize=4)
ax.axvline(covid_start, color='red', linestyle='--', linewidth=1.5,
           label='COVID-19 Lockdown (Mar 2020)')
ax.fill_between(monthly['Date_dt'], monthly['Unemployment_Rate'],
                alpha=0.15, color='#1565C0')
ax.yaxis.set_major_formatter(mtick.PercentFormatter())
ax.set_title("National Avg Unemployment Rate Over Time")
ax.set_xlabel("Date"); ax.set_ylabel("Unemployment Rate (%)")
ax.legend()

# ── 3. COVID vs Pre-COVID ────────────────────────────────────
ax = axes[0, 1]
covid_comp = df.groupby('COVID_Period')['Unemployment_Rate'].mean().reset_index()
bars = ax.bar(covid_comp['COVID_Period'], covid_comp['Unemployment_Rate'],
              color=['#4CAF50', '#F44336'], width=0.45, edgecolor='white')
ax.yaxis.set_major_formatter(mtick.PercentFormatter())
ax.set_title("Average Unemployment: Pre vs During COVID")
ax.set_ylabel("Avg Unemployment Rate (%)")
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.3, f"{bar.get_height():.2f}%",
            ha='center', fontweight='bold')

# ── 4. Top / Bottom States ───────────────────────────────────
state_avg = df.groupby('Region')['Unemployment_Rate'].mean().sort_values()
ax = axes[1, 0]
state_avg.tail(10).plot(kind='barh', ax=ax, color='#EF5350')
ax.set_title("Top 10 States — Highest Avg Unemployment")
ax.xaxis.set_major_formatter(mtick.PercentFormatter())
ax.set_xlabel("Avg Unemployment Rate (%)")

ax = axes[1, 1]
state_avg.head(10).plot(kind='barh', ax=ax, color='#66BB6A')
ax.set_title("Top 10 States — Lowest Avg Unemployment")
ax.xaxis.set_major_formatter(mtick.PercentFormatter())
ax.set_xlabel("Avg Unemployment Rate (%)")

# ── 5. Monthly Heatmap ───────────────────────────────────────
ax = axes[2, 0]
pivot = df.pivot_table(values='Unemployment_Rate',
                       index='Region', columns='Year', aggfunc='mean')
sns.heatmap(pivot, ax=ax, cmap='RdYlGn_r', annot=True, fmt='.1f',
            linewidths=0.3, cbar_kws={'label': 'Unemployment %'})
ax.set_title("Unemployment Rate by State & Year")
ax.set_xlabel(""); ax.set_ylabel("")

# ── 6. Rural vs Urban ────────────────────────────────────────
ax = axes[2, 1]
area_monthly = df.groupby(['Month', 'Area'])['Unemployment_Rate'].mean().reset_index()
area_monthly['Date_dt'] = area_monthly['Month'].dt.to_timestamp()
for area, col in [('Rural', '#388E3C'), ('Urban', '#1565C0')]:
    sub = area_monthly[area_monthly['Area'] == area]
    ax.plot(sub['Date_dt'], sub['Unemployment_Rate'],
            label=area, color=col, linewidth=2)
ax.axvline(covid_start, color='red', linestyle='--', linewidth=1.5, label='COVID Start')
ax.yaxis.set_major_formatter(mtick.PercentFormatter())
ax.set_title("Rural vs Urban Unemployment Over Time")
ax.legend()

plt.tight_layout()
plt.savefig('/home/claude/tasks/task2_results.png', dpi=150, bbox_inches='tight')
plt.close()

# ── 7. Print Key Insights ────────────────────────────────────
pre  = df[df['COVID_Period']=='Pre-COVID (2019)']['Unemployment_Rate'].mean()
post = df[df['COVID_Period']=='During COVID (2020)']['Unemployment_Rate'].mean()
print(f"\n🔍 Key Insights")
print(f"   Pre-COVID avg  : {pre:.2f}%")
print(f"   COVID avg      : {post:.2f}%")
print(f"   Increase       : +{post-pre:.2f}% ({(post-pre)/pre*100:.1f}% rise)")
print(f"   Worst state    : {state_avg.idxmax()} ({state_avg.max():.2f}%)")
print(f"   Best state     : {state_avg.idxmin()} ({state_avg.min():.2f}%)")
print("\n✅ Task 2 Complete — all charts saved.")
