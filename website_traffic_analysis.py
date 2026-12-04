"""
==============================================================================
  WEBSITE TRAFFIC ANALYSIS & BUSINESS INSIGHTS DASHBOARD
  Project 2 — Data Analytics with Python
  Reference: https://www.youtube.com/watch?v=VVsiQIwcEKc
==============================================================================
Covers:
  1. Website traffic dataset generation, schema check & missing-value cleaning
  2. Traffic overview: Sessions, Users, New Users & Bounce Rate trends/outliers
  3. Top traffic sources: Organic Search, Paid Ads, Referral, Direct, Social, Email
  4. User engagement metrics: Avg Session Duration & Pages/Session by segment
  5. Conversion rates, Goal Completions & multi-stage Conversion Funnel
  6. High-performing vs Low-performing pages quadrant & ranking analysis
  7. Executive Business Insights Dashboard (4 high-res PNGs + CSV exports)
==============================================================================
"""

import os
import tempfile
import warnings

# Use a writable local cache folder for Matplotlib so runs are fast and clean
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MPL_CACHE = os.path.join(tempfile.gettempdir(), "mpl_cache_syn_intern2")
os.makedirs(MPL_CACHE, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", MPL_CACHE)

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as FancyBboxPatch_mod
from matplotlib.patches import FancyBboxPatch
import seaborn as sns

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# 1. THEME & TYPOGRAPHY CONFIGURATION (No emoji glyph boxes!)
# ----------------------------------------------------------------------------
BG_DARK   = "#0b0f19"
BG_CARD   = "#131a2a"
BG_ACCENT = "#1c2539"
BORDER    = "#26324d"
TEXT_MAIN = "#f1f5f9"
TEXT_SUB  = "#94a3b8"
ACCENT    = "#38bdf8"
GREEN     = "#10b981"
AMBER     = "#f59e0b"
ROSE      = "#f43f5e"
VIOLET    = "#8b5cf6"
INDIGO    = "#6366f1"
CYAN      = "#06b6d4"

PALETTE = [ACCENT, GREEN, VIOLET, AMBER, ROSE, INDIGO]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "axes.facecolor": BG_CARD,
    "figure.facecolor": BG_DARK,
    "text.color": TEXT_MAIN,
    "axes.labelcolor": TEXT_SUB,
    "xtick.color": TEXT_SUB,
    "ytick.color": TEXT_SUB,
    "axes.edgecolor": BORDER,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": BORDER,
    "grid.linestyle": "--",
    "grid.alpha": 0.45,
})


def style_ax(ax, title="", xlabel="", ylabel="", grid_axis="both"):
    ax.set_facecolor(BG_CARD)
    ax.set_title(title, color=TEXT_MAIN, fontsize=11.5, fontweight="bold", loc="left", pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT_SUB, fontsize=9.5, labelpad=6)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT_SUB, fontsize=9.5, labelpad=6)
    ax.tick_params(colors=TEXT_SUB, labelsize=8.5)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color(BORDER)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=BORDER, linestyle="--", alpha=0.45)
    else:
        ax.grid(False)


def add_kpi_card(fig, rect, label, value, delta_text, accent_color):
    """Draw a sleek executive KPI metric card using normalized figure coordinates."""
    ax_k = fig.add_axes(rect)
    ax_k.set_axis_off()
    box = FancyBboxPatch(
        (0.02, 0.05), 0.96, 0.90,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=BG_CARD, edgecolor=BORDER, linewidth=1.2,
        transform=ax_k.transAxes
    )
    ax_k.add_patch(box)
    # Top accent bar
    top_bar = FancyBboxPatch(
        (0.04, 0.89), 0.92, 0.05,
        boxstyle="round,pad=0,rounding_size=0.02",
        facecolor=accent_color, edgecolor="none",
        transform=ax_k.transAxes
    )
    ax_k.add_patch(top_bar)
    ax_k.text(0.08, 0.67, label.upper(), color=TEXT_SUB, fontsize=8.5,
              fontweight="bold", transform=ax_k.transAxes)
    ax_k.text(0.08, 0.34, value, color=TEXT_MAIN, fontsize=17,
              fontweight="bold", transform=ax_k.transAxes)
    ax_k.text(0.08, 0.13, delta_text, color=accent_color, fontsize=8.5,
              fontweight="bold", transform=ax_k.transAxes)


# ----------------------------------------------------------------------------
# 2. GENERATE & PREPROCESS REALISTIC WEBSITE TRAFFIC DATASET
# ----------------------------------------------------------------------------
np.random.seed(2026)

dates = pd.date_range(start="2026-06-01", end="2026-11-30", freq="D")  # 183 days (6 months)
sources = ["Organic Search", "Paid Ads", "Direct", "Referral", "Social Media", "Email"]
devices = ["Desktop", "Mobile", "Tablet"]

source_profiles = {
    # source: (base_sessions, bounce_mean, dur_sec_mean, pages_mean, conv_rate_mean)
    "Organic Search": (420, 38.5, 245, 4.1, 3.85),
    "Paid Ads":       (290, 49.0, 175, 3.1, 4.40),
    "Direct":         (215, 35.0, 265, 4.4, 4.15),
    "Referral":       (145, 33.5, 280, 4.6, 5.10),
    "Social Media":   (195, 58.5, 125, 2.2, 1.85),
    "Email":          (110, 29.5, 295, 4.8, 6.25),
}

device_weights = {"Desktop": 0.44, "Mobile": 0.48, "Tablet": 0.08}
device_modifiers = {
    "Desktop": {"bounce": -4.0, "dur": 1.18, "pages": 1.15, "conv": 1.22},
    "Mobile":  {"bounce": +4.5, "dur": 0.86, "pages": 0.88, "conv": 0.84},
    "Tablet":  {"bounce": +1.0, "dur": 0.98, "pages": 0.96, "conv": 0.95},
}

records = []
for idx, dt in enumerate(dates):
    # Growth trend over 6 months + weekday vs weekend seasonality + campaign spikes
    growth = 1.0 + 0.28 * (idx / len(dates))
    is_weekend = dt.dayofweek >= 5
    seasonality = 0.82 if is_weekend else 1.06
    # Product launch / Black Friday campaign spikes
    campaign_boost = 1.0
    if pd.Timestamp("2026-09-14") <= dt <= pd.Timestamp("2026-09-20"):
        campaign_boost = 1.45  # Autumn Product Launch
    elif pd.Timestamp("2026-11-23") <= dt <= pd.Timestamp("2026-11-30"):
        campaign_boost = 1.65  # Black Friday / Cyber Week

    for src, (base_s, b_mean, d_mean, p_mean, c_mean) in source_profiles.items():
        for dev, d_wt in device_weights.items():
            mod = device_modifiers[dev]
            src_campaign = campaign_boost * (1.25 if src in ["Paid Ads", "Email"] and campaign_boost > 1 else 1.0)
            mean_sess = base_s * d_wt * growth * seasonality * src_campaign
            sessions = max(8, int(np.random.normal(mean_sess, mean_sess * 0.12)))
            users = max(6, int(sessions * np.random.uniform(0.76, 0.89)))
            new_users = max(3, int(users * np.random.uniform(0.54, 0.74)))

            bounce_rate = np.clip(np.random.normal(b_mean + mod["bounce"], 3.8), 15.0, 82.0)
            avg_duration = np.clip(np.random.normal(d_mean * mod["dur"], 24.0), 45.0, 520.0)
            pages_per_session = np.clip(
                np.random.normal(p_mean * mod["pages"], 0.42) - (bounce_rate - 42) * 0.02,
                1.1, 8.5
            )

            conv_rate = np.clip(
                np.random.normal(c_mean * mod["conv"], 0.55)
                + (pages_per_session - 3.5) * 0.35,
                0.35, 12.5
            )
            goal_completions = int(np.round(sessions * (conv_rate / 100.0)))
            revenue = round(goal_completions * np.random.uniform(48.0, 82.0), 2)

            records.append({
                "Date": dt,
                "TrafficSource": src,
                "Device": dev,
                "Sessions": sessions,
                "Users": users,
                "NewUsers": new_users,
                "BounceRate": round(bounce_rate, 2),
                "AvgSessionDurationSec": round(avg_duration, 1),
                "PagesPerSession": round(pages_per_session, 2),
                "GoalCompletions": goal_completions,
                "RevenueUSD": revenue,
            })

df = pd.DataFrame(records)

# Inject a tiny realistic fraction of missing values (0.4%) to demonstrate proper preprocessing
rng_null_idx = np.random.choice(df.index, size=12, replace=False)
df.loc[rng_null_idx[:6], "BounceRate"] = np.nan
df.loc[rng_null_idx[6:], "AvgSessionDurationSec"] = np.nan

# --- Preprocessing & Data Quality Check ---
null_summary_before = df.isnull().sum()
# Context-aware imputation by (TrafficSource, Device) median so channel nuances are preserved
df["BounceRate"] = df["BounceRate"].fillna(
    df.groupby(["TrafficSource", "Device"])["BounceRate"].transform("median")
)
df["AvgSessionDurationSec"] = df["AvgSessionDurationSec"].fillna(
    df.groupby(["TrafficSource", "Device"])["AvgSessionDurationSec"].transform("median")
)

# Derived analytical columns
df["ReturningUsers"] = df["Users"] - df["NewUsers"]
df["Pageviews"] = (df["Sessions"] * df["PagesPerSession"]).round().astype(int)
df["ConversionRate"] = np.where(
    df["Sessions"] > 0, (df["GoalCompletions"] / df["Sessions"] * 100).round(2), 0.0
)
df["Month"] = df["Date"].dt.strftime("%b %Y")
df["MonthOrder"] = df["Date"].dt.to_period("M")
df["DayName"] = df["Date"].dt.day_name()

# ----------------------------------------------------------------------------
# 3. GENERATE PAGE-LEVEL PERFORMANCE DATASET
# ----------------------------------------------------------------------------
page_specs = [
    # PagePath, Category, ShareWeight, AvgTimeOnPageSec, BounceRate, ExitRate, PageConvRate, GoalType
    ("/home",                 "Landing",    0.22, 142, 34.2, 21.5, 4.20, "Sign-Up / Demo"),
    ("/products/pro-suite",   "Product",    0.15, 238, 28.4, 19.8, 6.45, "Purchase"),
    ("/pricing",              "Commercial", 0.13, 210, 31.0, 24.2, 7.85, "Checkout Start"),
    ("/blog/analytics-guide", "Content",    0.12, 268, 46.5, 38.0, 2.95, "Newsletter"),
    ("/features/automation",  "Product",    0.09, 196, 33.8, 22.4, 5.10, "Demo Request"),
    ("/landing/summer-ads",   "Campaign",   0.08,  78, 66.8, 59.4, 1.35, "Lead Form"),
    ("/case-studies",         "Trust",      0.06, 254, 29.6, 20.1, 5.90, "Demo Request"),
    ("/checkout",             "Funnel",     0.05, 164, 24.5, 29.0, 9.40, "Purchase"),
    ("/blog/legacy-news",     "Content",    0.05,  64, 71.2, 65.8, 0.75, "Newsletter"),
    ("/support/faq",          "Support",    0.05, 185, 52.4, 47.6, 1.20, "Ticket / Contact"),
]

total_site_sessions = df["Sessions"].sum()
page_rows = []
for path, cat, wt, t_sec, b_rate, ex_rate, p_conv, g_type in page_specs:
    p_sessions = int(total_site_sessions * wt)
    p_views = int(p_sessions * np.random.uniform(1.28, 1.65))
    p_users = int(p_sessions * np.random.uniform(0.79, 0.90))
    p_goals = int(round(p_sessions * (p_conv / 100.0)))
    # Composite Page Health Score (0-100): rewards conversion & time, penalizes bounce/exit
    engagement_norm = min(100, (t_sec / 270) * 100)
    retention_norm = 100 - (0.6 * b_rate + 0.4 * ex_rate)
    conv_norm = min(100, (p_conv / 8.5) * 100)
    health_score = round(0.30 * engagement_norm + 0.30 * retention_norm + 0.40 * conv_norm, 1)

    if health_score >= 68:
        tier = "High Performing"
    elif health_score >= 45:
        tier = "Moderate"
    else:
        tier = "Low Performing (Fix)"

    page_rows.append({
        "PagePath": path,
        "Category": cat,
        "Pageviews": p_views,
        "Sessions": p_sessions,
        "UniqueVisitors": p_users,
        "AvgTimeOnPageSec": t_sec,
        "BounceRate": b_rate,
        "ExitRate": ex_rate,
        "ConversionRate": p_conv,
        "GoalCompletions": p_goals,
        "PrimaryGoal": g_type,
        "HealthScore": health_score,
        "PerformanceTier": tier,
    })

pages_df = pd.DataFrame(page_rows).sort_values("HealthScore", ascending=False).reset_index(drop=True)

# Save CSVs inside syn intern 2
traffic_csv = os.path.join(SCRIPT_DIR, "website_traffic_daily.csv")
pages_csv   = os.path.join(SCRIPT_DIR, "page_performance_summary.csv")
df.drop(columns=["MonthOrder"]).to_csv(traffic_csv, index=False)
pages_df.to_csv(pages_csv, index=False)

# ----------------------------------------------------------------------------
# 4. AGGREGATE SUMMARY METRICS & ANOMALY DETECTION
# ----------------------------------------------------------------------------
daily = df.groupby("Date").agg(
    Sessions=("Sessions", "sum"),
    Users=("Users", "sum"),
    NewUsers=("NewUsers", "sum"),
    Pageviews=("Pageviews", "sum"),
    GoalCompletions=("GoalCompletions", "sum"),
    RevenueUSD=("RevenueUSD", "sum"),
    WeightedBounce=("BounceRate", lambda s: np.average(s, weights=df.loc[s.index, "Sessions"])),
    WeightedDuration=("AvgSessionDurationSec", lambda s: np.average(s, weights=df.loc[s.index, "Sessions"])),
).reset_index()
daily["PagesPerSession"] = (daily["Pageviews"] / daily["Sessions"]).round(2)
daily["ConversionRate"]  = (daily["GoalCompletions"] / daily["Sessions"] * 100).round(2)
daily["Sessions7dMA"]    = daily["Sessions"].rolling(7, min_periods=1).mean()

# Z-score anomaly detection on daily sessions
sess_mean, sess_std = daily["Sessions"].mean(), daily["Sessions"].std()
daily["IsSpikeAnomaly"] = (daily["Sessions"] - sess_mean) / sess_std > 2.0

source_summary = df.groupby("TrafficSource").agg(
    Sessions=("Sessions", "sum"),
    Users=("Users", "sum"),
    NewUsers=("NewUsers", "sum"),
    Pageviews=("Pageviews", "sum"),
    GoalCompletions=("GoalCompletions", "sum"),
    RevenueUSD=("RevenueUSD", "sum"),
    BounceRate=("BounceRate", lambda s: round(np.average(s, weights=df.loc[s.index, "Sessions"]), 2)),
    AvgDurationSec=("AvgSessionDurationSec", lambda s: round(np.average(s, weights=df.loc[s.index, "Sessions"]), 1)),
).reset_index()
source_summary["PagesPerSession"] = (source_summary["Pageviews"] / source_summary["Sessions"]).round(2)
source_summary["ConversionRate"]  = (source_summary["GoalCompletions"] / source_summary["Sessions"] * 100).round(2)
source_summary["SharePct"]        = (source_summary["Sessions"] / source_summary["Sessions"].sum() * 100).round(1)
source_summary = source_summary.sort_values("Sessions", ascending=False).reset_index(drop=True)

device_summary = df.groupby("Device").agg(
    Sessions=("Sessions", "sum"),
    Users=("Users", "sum"),
    GoalCompletions=("GoalCompletions", "sum"),
    BounceRate=("BounceRate", lambda s: round(np.average(s, weights=df.loc[s.index, "Sessions"]), 2)),
    AvgDurationSec=("AvgSessionDurationSec", lambda s: round(np.average(s, weights=df.loc[s.index, "Sessions"]), 1)),
    PagesPerSession=("PagesPerSession", lambda s: round(np.average(s, weights=df.loc[s.index, "Sessions"]), 2)),
).reset_index()
device_summary["ConversionRate"] = (device_summary["GoalCompletions"] / device_summary["Sessions"] * 100).round(2)

total_sessions   = int(daily["Sessions"].sum())
total_users      = int(daily["Users"].sum())
overall_bounce   = round(np.average(daily["WeightedBounce"], weights=daily["Sessions"]), 2)
overall_duration = round(np.average(daily["WeightedDuration"], weights=daily["Sessions"]), 1)
overall_pps      = round(daily["Pageviews"].sum() / total_sessions, 2)
total_goals      = int(daily["GoalCompletions"].sum())
overall_conv     = round(total_goals / total_sessions * 100, 2)
total_revenue    = round(daily["RevenueUSD"].sum(), 2)

# Compare last 30 days vs first 30 days for growth deltas
first30_sess = daily.iloc[:30]["Sessions"].mean()
last30_sess  = daily.iloc[-30:]["Sessions"].mean()
sess_growth_pct = (last30_sess - first30_sess) / first30_sess * 100

print("=" * 76)
print("  WEBSITE TRAFFIC ANALYSIS — EXECUTIVE SUMMARY (JUN - NOV 2026)")
print("=" * 76)
print(f"  Missing values imputed : {int(null_summary_before.sum())} cells -> {int(df.isnull().sum().sum())} remaining")
print(f"  Total Sessions         : {total_sessions:,}  (+{sess_growth_pct:.1f}% 6M growth)")
print(f"  Total Users            : {total_users:,}")
print(f"  Weighted Bounce Rate   : {overall_bounce:.2f}%")
print(f"  Avg Session Duration   : {overall_duration:.1f}s ({overall_duration/60:.2f} min)")
print(f"  Pages / Session        : {overall_pps:.2f}")
print(f"  Goal Completions       : {total_goals:,}  (Conv. Rate: {overall_conv:.2f}%)")
print(f"  Attributed Revenue     : ${total_revenue:,.2f}")
print(f"  Detected Traffic Spikes: {int(daily['IsSpikeAnomaly'].sum())} anomalous campaign days (>2 SD)")
print("-" * 76)
print("\n[Top Traffic Sources]")
print(source_summary[["TrafficSource", "Sessions", "SharePct", "BounceRate", "PagesPerSession", "ConversionRate", "GoalCompletions"]].to_string(index=False))
print("\n[Page Performance Ranking]")
print(pages_df[["PagePath", "Sessions", "BounceRate", "ConversionRate", "HealthScore", "PerformanceTier"]].to_string(index=False))
print("=" * 76)


# ============================================================================
# FIGURE 1 — EXECUTIVE WEBSITE TRAFFIC DASHBOARD
# ============================================================================
fig1 = plt.figure(figsize=(20, 12), facecolor=BG_DARK)
fig1.text(0.04, 0.955, "WEBSITE TRAFFIC EXECUTIVE DASHBOARD",
          color=TEXT_MAIN, fontsize=20, fontweight="bold")
fig1.text(0.04, 0.928, "6-Month Performance Overview (Jun - Nov 2026)  |  Sessions, Users, Bounce Rate, Engagement & Conversions",
          color=TEXT_SUB, fontsize=10.5)

# 6 Top KPI Cards
kpi_specs = [
    ("Total Sessions",     f"{total_sessions:,}",           f"+{sess_growth_pct:.1f}% vs Jun", ACCENT),
    ("Unique Users",       f"{total_users:,}",              f"{df['NewUsers'].sum()/total_users*100:.1f}% New Visitors", CYAN),
    ("Bounce Rate",        f"{overall_bounce:.1f}%",        "Target < 45.0% (Healthy)", GREEN),
    ("Avg Session Time",   f"{int(overall_duration//60)}m {int(overall_duration%60):02d}s", f"{overall_pps:.2f} Pages / Session", VIOLET),
    ("Conversion Rate",    f"{overall_conv:.2f}%",          f"{total_goals:,} Goal Completions", AMBER),
    ("Goal Revenue",       f"${total_revenue/1000:,.1f}K",  f"${total_revenue/total_goals:.2f} Avg / Goal", ROSE),
]
card_w = 0.146
gap = 0.0088
for i, (lbl, val, dlt, clr) in enumerate(kpi_specs):
    left = 0.04 + i * (card_w + gap)
    add_kpi_card(fig1, [left, 0.79, card_w, 0.115], lbl, val, dlt, clr)

gs1 = gridspec.GridSpec(2, 3, figure=fig1, left=0.045, right=0.97, top=0.74, bottom=0.06,
                        hspace=0.38, wspace=0.26)

# 1A: Daily Sessions, Users & Anomaly Spikes (spans 2 cols)
ax1a = fig1.add_subplot(gs1[0, :2])
style_ax(ax1a, "Daily Website Sessions & 7-Day Moving Average (with Campaign Spikes)",
         "Date", "Sessions")
ax1a.fill_between(daily["Date"], daily["Sessions"], color=ACCENT, alpha=0.14)
ax1a.plot(daily["Date"], daily["Sessions"], color=ACCENT, alpha=0.55, linewidth=1.2, label="Daily Sessions")
ax1a.plot(daily["Date"], daily["Sessions7dMA"], color=GREEN, linewidth=2.4, label="7-Day Moving Avg")
spikes = daily[daily["IsSpikeAnomaly"]]
ax1a.scatter(spikes["Date"], spikes["Sessions"], color=ROSE, s=48, zorder=5,
             label=f"Campaign Spikes ({len(spikes)} days)")
ax1a.annotate("Autumn Launch", xy=(pd.Timestamp("2026-09-17"), daily.loc[daily["Date"]=="2026-09-17", "Sessions"].values[0]),
              xytext=(pd.Timestamp("2026-08-18"), daily["Sessions"].max()*0.88),
              arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.3),
              color=AMBER, fontsize=8.5, fontweight="bold")
ax1a.annotate("Black Friday Peak", xy=(pd.Timestamp("2026-11-26"), daily["Sessions"].max()),
              xytext=(pd.Timestamp("2026-10-12"), daily["Sessions"].max()*0.96),
              arrowprops=dict(arrowstyle="->", color=ROSE, lw=1.3),
              color=ROSE, fontsize=8.5, fontweight="bold")
ax1a.legend(facecolor=BG_ACCENT, edgecolor=BORDER, labelcolor=TEXT_MAIN, fontsize=8.5, loc="upper left")

# 1B: Traffic Share Donut Chart
ax1b = fig1.add_subplot(gs1[0, 2])
ax1b.set_facecolor(BG_CARD)
wedges, texts, autotexts = ax1b.pie(
    source_summary["Sessions"],
    labels=None,
    autopct=lambda p: f"{p:.1f}%" if p >= 7 else "",
    startangle=140,
    colors=PALETTE,
    pctdistance=0.77,
    wedgeprops=dict(width=0.44, edgecolor=BG_CARD, linewidth=2.2),
    textprops=dict(color=TEXT_MAIN, fontsize=8.5, fontweight="bold"),
)
ax1b.text(0, 0.06, f"{total_sessions//1000}K", ha="center", va="center",
          color=TEXT_MAIN, fontsize=16, fontweight="bold")
ax1b.text(0, -0.14, "Sessions", ha="center", va="center", color=TEXT_SUB, fontsize=8.5)
ax1b.set_title("Traffic Share by Channel", color=TEXT_MAIN, fontsize=11.5, fontweight="bold", loc="left", pad=10)
ax1b.legend(wedges, [f"{r.TrafficSource} ({r.SharePct}%)" for _, r in source_summary.iterrows()],
            facecolor=BG_ACCENT, edgecolor=BORDER, labelcolor=TEXT_MAIN,
            fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.16), ncol=2)

# 1C: Monthly New vs Returning Users (Stacked Bar)
ax1c = fig1.add_subplot(gs1[1, 0])
style_ax(ax1c, "Monthly New vs Returning Users", "Month", "Users", grid_axis="y")
monthly_u = df.groupby(["MonthOrder", "Month"]).agg(
    NewUsers=("NewUsers", "sum"), ReturningUsers=("ReturningUsers", "sum")
).reset_index()
x_m = np.arange(len(monthly_u))
ax1c.bar(x_m, monthly_u["NewUsers"], width=0.56, color=ACCENT, label="New Users")
ax1c.bar(x_m, monthly_u["ReturningUsers"], width=0.56, bottom=monthly_u["NewUsers"],
         color=VIOLET, label="Returning Users")
ax1c.set_xticks(x_m)
ax1c.set_xticklabels([m.split()[0] for m in monthly_u["Month"]])
ax1c.legend(facecolor=BG_ACCENT, edgecolor=BORDER, labelcolor=TEXT_MAIN, fontsize=8.5)

# 1D: Bounce Rate Distribution & Benchmarks
ax1d = fig1.add_subplot(gs1[1, 1])
style_ax(ax1d, "Daily Site Bounce Rate Distribution", "Bounce Rate (%)", "Days")
ax1d.hist(daily["WeightedBounce"], bins=22, color=CYAN, edgecolor=BG_CARD, alpha=0.85)
ax1d.axvline(overall_bounce, color=AMBER, linestyle="--", linewidth=2,
             label=f"Avg: {overall_bounce:.1f}%")
ax1d.axvline(45.0, color=ROSE, linestyle=":", linewidth=1.8, label="Benchmark: 45%")
ax1d.legend(facecolor=BG_ACCENT, edgecolor=BORDER, labelcolor=TEXT_MAIN, fontsize=8.5)

# 1E: Device Split — Sessions vs Conversion Rate
ax1e = fig1.add_subplot(gs1[1, 2])
style_ax(ax1e, "Device Traffic vs Conversion Rate", "Device", "Sessions (Thousands)", grid_axis="y")
dev_order = device_summary.sort_values("Sessions", ascending=False)
xd = np.arange(len(dev_order))
bars_d = ax1e.bar(xd - 0.17, dev_order["Sessions"] / 1000.0, width=0.34, color=INDIGO, label="Sessions (K)")
ax1e.set_xticks(xd)
ax1e.set_xticklabels(dev_order["Device"])
ax1e_t = ax1e.twinx()
ax1e_t.spines["top"].set_visible(False)
ax1e_t.spines["right"].set_color(BORDER)
ax1e_t.tick_params(colors=GREEN, labelsize=8.5)
bars_c = ax1e_t.bar(xd + 0.17, dev_order["ConversionRate"], width=0.34, color=GREEN, label="Conv. Rate (%)")
ax1e_t.set_ylabel("Conversion Rate (%)", color=GREEN, fontsize=9)
ax1e_t.set_ylim(0, 6.0)
for b in bars_c:
    ax1e_t.text(b.get_x() + b.get_width()/2, b.get_height() + 0.12,
                f"{b.get_height():.2f}%", ha="center", color=GREEN, fontsize=8.5, fontweight="bold")
lines1, labels1 = ax1e.get_legend_handles_labels()
lines2, labels2 = ax1e_t.get_legend_handles_labels()
ax1e.legend(lines1 + lines2, labels1 + labels2, facecolor=BG_ACCENT, edgecolor=BORDER,
            labelcolor=TEXT_MAIN, fontsize=8, loc="upper right")

fig1_path = os.path.join(SCRIPT_DIR, "fig1_executive_dashboard.png")
plt.savefig(fig1_path, dpi=160, facecolor=BG_DARK)
plt.close(fig1)
print(f"[Saved] {fig1_path}")


# ============================================================================
# FIGURE 2 — TRAFFIC SOURCES & USER ENGAGEMENT DEEP DIVE
# ============================================================================
fig2 = plt.figure(figsize=(20, 11.5), facecolor=BG_DARK)
fig2.text(0.04, 0.95, "TRAFFIC SOURCES & USER ENGAGEMENT ANALYSIS",
          color=TEXT_MAIN, fontsize=19, fontweight="bold")
fig2.text(0.04, 0.923, "Channel Acquisition Volume, Bounce Rate, Session Duration & Pages/Session Comparison",
          color=TEXT_SUB, fontsize=10.5)

gs2 = gridspec.GridSpec(2, 3, figure=fig2, left=0.075, right=0.96, top=0.87, bottom=0.08,
                        hspace=0.38, wspace=0.28)

# 2A: Sessions & Users by Traffic Source (Horizontal Grouped Bar)
ax2a = fig2.add_subplot(gs2[0, 0])
style_ax(ax2a, "Sessions vs Unique Users by Source", "Count (Thousands)", "", grid_axis="x")
s_rev = source_summary.iloc[::-1]
y_pos = np.arange(len(s_rev))
ax2a.barh(y_pos + 0.18, s_rev["Sessions"]/1000, height=0.35, color=ACCENT, label="Sessions (K)")
ax2a.barh(y_pos - 0.18, s_rev["Users"]/1000, height=0.35, color=VIOLET, label="Users (K)")
ax2a.set_yticks(y_pos)
ax2a.set_yticklabels(s_rev["TrafficSource"])
for i, v in enumerate(s_rev["Sessions"]/1000):
    ax2a.text(v + 1.5, i + 0.18, f"{v:.1f}K", va="center", color=TEXT_MAIN, fontsize=8, fontweight="bold")
ax2a.set_xlim(0, s_rev["Sessions"].max()/1000 * 1.22)
ax2a.legend(facecolor=BG_ACCENT, edgecolor=BORDER, labelcolor=TEXT_MAIN, fontsize=8)

# 2B: Bounce Rate by Traffic Source (Color-coded against threshold)
ax2b = fig2.add_subplot(gs2[0, 1])
style_ax(ax2b, "Bounce Rate by Traffic Source", "Traffic Source", "Bounce Rate (%)", grid_axis="y")
b_sorted = source_summary.sort_values("BounceRate", ascending=True)
b_colors = [GREEN if v < 40 else (AMBER if v < 52 else ROSE) for v in b_sorted["BounceRate"]]
bars_2b = ax2b.bar(b_sorted["TrafficSource"], b_sorted["BounceRate"], color=b_colors, width=0.54)
ax2b.axhline(overall_bounce, color=ACCENT, linestyle="--", linewidth=1.6, label=f"Site Avg ({overall_bounce:.1f}%)")
ax2b.tick_params(axis="x", rotation=20)
ax2b.set_ylim(0, 72)
for b in bars_2b:
    ax2b.text(b.get_x() + b.get_width()/2, b.get_height() + 1.2,
              f"{b.get_height():.1f}%", ha="center", color=TEXT_MAIN, fontsize=8.5, fontweight="bold")
ax2b.legend(facecolor=BG_ACCENT, edgecolor=BORDER, labelcolor=TEXT_MAIN, fontsize=8.5)

# 2C: Engagement Matrix — Avg Session Duration vs Pages/Session (Bubble = Sessions)
ax2c = fig2.add_subplot(gs2[0, 2])
style_ax(ax2c, "Channel Engagement Quadrant", "Avg Session Duration (sec)", "Pages / Session")
for i, row in source_summary.iterrows():
    ax2c.scatter(row["AvgDurationSec"], row["PagesPerSession"],
                 s=row["Sessions"] / 140, color=PALETTE[i % len(PALETTE)],
                 alpha=0.85, edgecolors=TEXT_MAIN, linewidth=1.2, zorder=4)
    ax2c.annotate(row["TrafficSource"],
                  (row["AvgDurationSec"], row["PagesPerSession"]),
                  xytext=(8, 6), textcoords="offset points",
                  color=TEXT_MAIN, fontsize=8.5, fontweight="bold")
ax2c.axvline(overall_duration, color=BORDER, linestyle="--")
ax2c.axhline(overall_pps, color=BORDER, linestyle="--")
ax2c.set_xlim(95, 355)
ax2c.set_ylim(1.3, 5.75)
ax2c.text(348, 5.52, "HIGH ENGAGEMENT ZONE", ha="right", color=GREEN, fontsize=8, fontweight="bold")
ax2c.text(102, 1.45, "LOW ENGAGEMENT ZONE", ha="left", color=ROSE, fontsize=8, fontweight="bold")

# 2D: Session Duration Distribution by Source (Box Plot)
ax2d = fig2.add_subplot(gs2[1, 0])
style_ax(ax2d, "Session Duration Spread by Channel", "Traffic Source", "Avg Session Duration (sec)", grid_axis="y")
src_order = source_summary["TrafficSource"].tolist()
box_data = [df[df["TrafficSource"] == s]["AvgSessionDurationSec"].values for s in src_order]
bp = ax2d.boxplot(box_data, labels=src_order, patch_artist=True,
                  medianprops=dict(color=AMBER, linewidth=2),
                  whiskerprops=dict(color=TEXT_SUB),
                  capprops=dict(color=TEXT_SUB),
                  flierprops=dict(marker="o", markerfacecolor=ROSE, markersize=3, alpha=0.5))
for patch, clr in zip(bp["boxes"], PALETTE):
    patch.set_facecolor(clr)
    patch.set_alpha(0.65)
ax2d.tick_params(axis="x", rotation=20)

# 2E: Pages/Session Heatmap (Traffic Source x Device)
ax2e = fig2.add_subplot(gs2[1, 1])
piv_pps = df.pivot_table(values="PagesPerSession", index="TrafficSource", columns="Device", aggfunc="mean")
piv_pps = piv_pps.loc[src_order, ["Desktop", "Tablet", "Mobile"]]
sns.heatmap(piv_pps, ax=ax2e, cmap="YlGnBu", annot=True, fmt=".2f",
            cbar_kws={"shrink": 0.82}, linewidths=1, linecolor=BG_DARK,
            annot_kws={"size": 9.5, "weight": "bold"})
ax2e.set_title("Pages / Session (Source x Device)", color=TEXT_MAIN, fontsize=11.5, fontweight="bold", loc="left", pad=10)
ax2e.set_xlabel("Device", color=TEXT_SUB, fontsize=9.5)
ax2e.set_ylabel("")
ax2e.tick_params(colors=TEXT_SUB, labelsize=8.5)

# 2F: Day-of-Week Engagement & Traffic Rhythm
ax2f = fig2.add_subplot(gs2[1, 2])
style_ax(ax2f, "Weekly Traffic & Duration Rhythm", "Day of Week", "Avg Daily Sessions", grid_axis="y")
dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
daily["DayName"] = daily["Date"].dt.day_name()
dow = daily.groupby("DayName").agg(
    AvgSessions=("Sessions", "mean"), AvgDur=("WeightedDuration", "mean")
).reindex(dow_order).reset_index()
x_dw = np.arange(len(dow))
ax2f.bar(x_dw, dow["AvgSessions"], color=ACCENT, alpha=0.8, width=0.55, label="Avg Sessions")
ax2f.set_xticks(x_dw)
ax2f.set_xticklabels([d[:3] for d in dow["DayName"]])
ax2f_t = ax2f.twinx()
ax2f_t.spines["top"].set_visible(False)
ax2f_t.spines["right"].set_color(BORDER)
ax2f_t.plot(x_dw, dow["AvgDur"], color=AMBER, marker="o", linewidth=2.2, label="Avg Duration (s)")
ax2f_t.set_ylabel("Avg Duration (sec)", color=AMBER, fontsize=9)
ax2f_t.tick_params(colors=AMBER, labelsize=8.5)

fig2_path = os.path.join(SCRIPT_DIR, "fig2_traffic_sources_engagement.png")
plt.savefig(fig2_path, dpi=160, facecolor=BG_DARK)
plt.close(fig2)
print(f"[Saved] {fig2_path}")


# ============================================================================
# FIGURE 3 — CONVERSION RATES, GOAL COMPLETIONS & FUNNEL TRACKING
# ============================================================================
fig3 = plt.figure(figsize=(20, 11.5), facecolor=BG_DARK)
fig3.text(0.04, 0.95, "CONVERSION RATES & GOAL COMPLETION TRACKING",
          color=TEXT_MAIN, fontsize=19, fontweight="bold")
fig3.text(0.04, 0.923, "Multi-Stage Conversion Funnel, Channel Efficiency, Engagement-to-Conversion Correlation & Goal Mix",
          color=TEXT_SUB, fontsize=10.5)

gs3 = gridspec.GridSpec(2, 3, figure=fig3, left=0.105, right=0.96, top=0.87, bottom=0.08,
                        hspace=0.38, wspace=0.28)

# 3A: Multi-Stage Website Conversion Funnel
ax3a = fig3.add_subplot(gs3[0, 0])
style_ax(ax3a, "Website User Conversion Funnel", "Users / Sessions", "", grid_axis="x")
engaged_sessions = int(total_sessions * (1 - overall_bounce / 100.0))
product_views    = int(engaged_sessions * 0.62)
intent_actions   = int(product_views * 0.34)
funnel_stages = [
    ("1. Total Sessions",       total_sessions,   ACCENT),
    ("2. Engaged Sessions",     engaged_sessions, CYAN),
    ("3. Product / Pricing",    product_views,    VIOLET),
    ("4. Checkout / Lead Form", intent_actions,   AMBER),
    ("5. Goal Completions",     total_goals,      GREEN),
]
f_labels = [s[0] for s in funnel_stages][::-1]
f_vals   = [s[1] for s in funnel_stages][::-1]
f_clrs   = [s[2] for s in funnel_stages][::-1]
bars_f = ax3a.barh(f_labels, f_vals, color=f_clrs, height=0.56)
ax3a.set_xlim(0, total_sessions * 1.32)
for b, val in zip(bars_f, f_vals):
    pct_of_top = val / total_sessions * 100
    ax3a.text(val + total_sessions * 0.02, b.get_y() + b.get_height()/2,
              f"{val:,} ({pct_of_top:.1f}%)", va="center", color=TEXT_MAIN, fontsize=8.5, fontweight="bold")

# 3B: Conversion Rate vs Goal Volume by Traffic Source
ax3b = fig3.add_subplot(gs3[0, 1])
style_ax(ax3b, "Conversion Rate & Goal Completions by Source", "Traffic Source", "Goal Completions", grid_axis="y")
c_sorted = source_summary.sort_values("ConversionRate", ascending=False)
xc = np.arange(len(c_sorted))
ax3b.bar(xc, c_sorted["GoalCompletions"], width=0.52, color=VIOLET, alpha=0.82, label="Goal Completions")
ax3b.set_xticks(xc)
ax3b.set_xticklabels(c_sorted["TrafficSource"], rotation=20)
ax3b_t = ax3b.twinx()
ax3b_t.spines["top"].set_visible(False)
ax3b_t.spines["right"].set_color(BORDER)
ax3b_t.plot(xc, c_sorted["ConversionRate"], color=GREEN, marker="D", markersize=7, linewidth=2.3, label="Conv. Rate (%)")
ax3b_t.set_ylabel("Conversion Rate (%)", color=GREEN, fontsize=9)
ax3b_t.tick_params(colors=GREEN, labelsize=8.5)
ax3b_t.set_ylim(0, c_sorted["ConversionRate"].max() * 1.25)
for i, r_val in enumerate(c_sorted["ConversionRate"]):
    ax3b_t.text(i, r_val + 0.28, f"{r_val:.2f}%", ha="center", color=GREEN, fontsize=8.5, fontweight="bold")

# 3C: Goal Completions Breakdown by Goal Type
ax3c = fig3.add_subplot(gs3[0, 2])
ax3c.set_facecolor(BG_CARD)
goal_types = ["Product Purchase", "Account Sign-Up", "Demo Request", "Newsletter Sub"]
goal_shares = [0.34, 0.29, 0.21, 0.16]
goal_counts = [int(round(total_goals * s)) for s in goal_shares]
wedges_g, _, autotexts_g = ax3c.pie(
    goal_counts,
    labels=None,
    autopct="%1.1f%%",
    startangle=125,
    colors=[GREEN, ACCENT, VIOLET, AMBER],
    pctdistance=0.74,
    wedgeprops=dict(width=0.45, edgecolor=BG_CARD, linewidth=2),
    textprops=dict(color=TEXT_MAIN, fontsize=8.5, fontweight="bold"),
)
ax3c.text(0, 0.05, f"{total_goals:,}", ha="center", va="center", color=TEXT_MAIN, fontsize=15, fontweight="bold")
ax3c.text(0, -0.14, "Total Goals", ha="center", va="center", color=TEXT_SUB, fontsize=8.5)
ax3c.set_title("Goal Completions Breakdown", color=TEXT_MAIN, fontsize=11.5, fontweight="bold", loc="left", pad=10)
ax3c.legend(wedges_g, [f"{g} ({c:,})" for g, c in zip(goal_types, goal_counts)],
            facecolor=BG_ACCENT, edgecolor=BORDER, labelcolor=TEXT_MAIN,
            fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.15), ncol=2)

# 3D: Weekly Conversion Rate & Goal Completions Trend (spans 2 cols)
ax3d = fig3.add_subplot(gs3[1, :2])
style_ax(ax3d, "Weekly Goal Completions & Conversion Rate Trend", "Week Starting", "Weekly Goal Completions", grid_axis="y")
weekly = daily.resample("W-MON", on="Date").agg(
    Sessions=("Sessions", "sum"), GoalCompletions=("GoalCompletions", "sum")
).reset_index()
weekly["ConvRate"] = (weekly["GoalCompletions"] / weekly["Sessions"] * 100).round(2)
ax3d.bar(weekly["Date"], weekly["GoalCompletions"], width=4.8, color=CYAN, alpha=0.55, label="Weekly Goal Completions")
ax3d_t = ax3d.twinx()
ax3d_t.spines["top"].set_visible(False)
ax3d_t.spines["right"].set_color(BORDER)
ax3d_t.plot(weekly["Date"], weekly["ConvRate"], color=AMBER, marker="o", linewidth=2.3, label="Conversion Rate (%)")
ax3d_t.set_ylabel("Conversion Rate (%)", color=AMBER, fontsize=9)
ax3d_t.tick_params(colors=AMBER, labelsize=8.5)
ax3d_t.set_ylim(2.5, 5.5)
l1, lb1 = ax3d.get_legend_handles_labels()
l2, lb2 = ax3d_t.get_legend_handles_labels()
ax3d.legend(l1 + l2, lb1 + lb2, facecolor=BG_ACCENT, edgecolor=BORDER, labelcolor=TEXT_MAIN, fontsize=8.5, loc="upper left")

# 3E: Pages/Session vs Conversion Rate Scatter + Correlation
ax3e = fig3.add_subplot(gs3[1, 2])
style_ax(ax3e, "Engagement vs Conversion Rate", "Pages / Session", "Conversion Rate (%)")
sample_df = df.sample(450, random_state=42)
sc = ax3e.scatter(sample_df["PagesPerSession"], sample_df["ConversionRate"],
                  c=sample_df["BounceRate"], cmap="viridis_r", s=24, alpha=0.72)
m_slope, b_int = np.polyfit(df["PagesPerSession"], df["ConversionRate"], 1)
x_ln = np.linspace(df["PagesPerSession"].min(), df["PagesPerSession"].max(), 100)
ax3e.plot(x_ln, m_slope * x_ln + b_int, color=ROSE, linewidth=2.2, label="Linear Fit")
corr_ec = df["PagesPerSession"].corr(df["ConversionRate"])
ax3e.text(0.05, 0.90, f"r = {corr_ec:.2f} (Strong +ve)", transform=ax3e.transAxes,
          color=GREEN, fontsize=9.5, fontweight="bold")
cbar = plt.colorbar(sc, ax=ax3e, shrink=0.82)
cbar.set_label("Bounce Rate (%)", color=TEXT_SUB, fontsize=8)
cbar.ax.yaxis.set_tick_params(color=TEXT_SUB, labelcolor=TEXT_SUB, labelsize=7.5)
ax3e.legend(facecolor=BG_ACCENT, edgecolor=BORDER, labelcolor=TEXT_MAIN, fontsize=8, loc="lower right")

fig3_path = os.path.join(SCRIPT_DIR, "fig3_conversions_goals.png")
plt.savefig(fig3_path, dpi=160, facecolor=BG_DARK)
plt.close(fig3)
print(f"[Saved] {fig3_path}")


# ============================================================================
# FIGURE 4 — HIGH vs LOW PERFORMING PAGES & STRATEGIC INSIGHTS
# ============================================================================
fig4 = plt.figure(figsize=(20, 11.5), facecolor=BG_DARK)
fig4.text(0.04, 0.95, "PAGE PERFORMANCE MATRIX & STRATEGIC BUSINESS INSIGHTS",
          color=TEXT_MAIN, fontsize=19, fontweight="bold")
fig4.text(0.04, 0.923, "High-Performing vs Low-Performing Pages, Traffic-Conversion Matrix, Bounce/Exit Diagnostics & Action Plan",
          color=TEXT_SUB, fontsize=10.5)

gs4 = gridspec.GridSpec(2, 3, figure=fig4, left=0.105, right=0.96, top=0.87, bottom=0.09,
                        hspace=0.38, wspace=0.28)

# 4A: Page Health Score Ranking (High vs Low Performing)
ax4a = fig4.add_subplot(gs4[0, 0])
style_ax(ax4a, "Page Performance Health Score (0-100)", "Composite Health Score", "", grid_axis="x")
p_rev = pages_df.iloc[::-1]
tier_colors = [
    GREEN if t == "High Performing" else (AMBER if t == "Moderate" else ROSE)
    for t in p_rev["PerformanceTier"]
]
bars_4a = ax4a.barh(p_rev["PagePath"], p_rev["HealthScore"], color=tier_colors, height=0.58)
ax4a.set_xlim(0, 102)
for b in bars_4a:
    ax4a.text(b.get_width() + 1.5, b.get_y() + b.get_height()/2,
              f"{b.get_width():.1f}", va="center", color=TEXT_MAIN, fontsize=8.5, fontweight="bold")

# 4B: Page Traffic vs Conversion Quadrant (spans 2 cols)
ax4b = fig4.add_subplot(gs4[0, 1:])
style_ax(ax4b, "Page Strategy Matrix: Sessions Volume vs Conversion Rate (Bubble = Goal Completions)",
         "Page Sessions (Thousands)", "Page Conversion Rate (%)")
med_sess = pages_df["Sessions"].median() / 1000.0
med_conv = pages_df["ConversionRate"].median()
for _, r in pages_df.iterrows():
    clr = GREEN if r["PerformanceTier"] == "High Performing" else (AMBER if r["PerformanceTier"] == "Moderate" else ROSE)
    ax4b.scatter(r["Sessions"]/1000.0, r["ConversionRate"],
                 s=max(90, r["GoalCompletions"] / 4.2), color=clr,
                 alpha=0.85, edgecolors=TEXT_MAIN, linewidth=1.2, zorder=4)
    y_off = -3 if r["PagePath"] == "/blog/legacy-news" else (9 if r["PagePath"] == "/support/faq" else 7)
    ax4b.annotate(r["PagePath"], (r["Sessions"]/1000.0, r["ConversionRate"]),
                  xytext=(13, y_off), textcoords="offset points",
                  color=TEXT_MAIN, fontsize=8.5, fontweight="bold")
ax4b.axvline(med_sess, color=BORDER, linestyle="--", linewidth=1.4)
ax4b.axhline(med_conv, color=BORDER, linestyle="--", linewidth=1.4)
ax4b.set_xlim(8, pages_df["Sessions"].max()/1000.0 * 1.20)
ax4b.set_ylim(-0.8, 11.0)
ax4b.text(pages_df["Sessions"].max()/1000.0 * 1.17, 10.3, "STARS (Scale Traffic)", ha="right", color=GREEN, fontsize=8.5, fontweight="bold")
ax4b.text(9.5, 10.3, "HIDDEN GEMS (Promote Links)", ha="left", color=CYAN, fontsize=8.5, fontweight="bold")
ax4b.text(pages_df["Sessions"].max()/1000.0 * 1.17, -0.5, "LEAKY HIGH-TRAFFIC (Optimize CRO)", ha="right", color=AMBER, fontsize=8.5, fontweight="bold")
ax4b.text(9.5, -0.5, "UNDERPERFORMING (Redesign)", ha="left", color=ROSE, fontsize=8.5, fontweight="bold")

# 4C: Bounce Rate vs Exit Rate on Key Pages
ax4c = fig4.add_subplot(gs4[1, :2])
style_ax(ax4c, "Page Friction Audit: Bounce Rate vs Exit Rate (%)", "Page Path", "Percentage (%)", grid_axis="y")
xp = np.arange(len(pages_df))
ax4c.bar(xp - 0.18, pages_df["BounceRate"], width=0.35, color=ROSE, alpha=0.85, label="Bounce Rate (%)")
ax4c.bar(xp + 0.18, pages_df["ExitRate"], width=0.35, color=AMBER, alpha=0.85, label="Exit Rate (%)")
ax4c.axhline(50.0, color=TEXT_SUB, linestyle=":", linewidth=1.3, label="50% Friction Alert")
ax4c.set_xticks(xp)
ax4c.set_xticklabels(pages_df["PagePath"], rotation=20, ha="right")
ax4c.legend(facecolor=BG_ACCENT, edgecolor=BORDER, labelcolor=TEXT_MAIN, fontsize=8.5)

# 4D: Executive Insights & Actionable Recommendations Card
ax4d = fig4.add_subplot(gs4[1, 2])
ax4d.set_facecolor(BG_CARD)
ax4d.set_xticks([])
ax4d.set_yticks([])
for sp in ax4d.spines.values():
    sp.set_visible(True)
    sp.set_color(BORDER)
ax4d.set_title("Actionable Business Insights", color=TEXT_MAIN, fontsize=11.5, fontweight="bold", loc="left", pad=10)

insight_lines = [
    ("KEY FINDINGS", ACCENT, True),
    (f"• Organic Search drives {source_summary.iloc[0]['SharePct']}% of sessions with", TEXT_MAIN, False),
    (f"  healthy {source_summary.iloc[0]['BounceRate']}% bounce & {source_summary.iloc[0]['ConversionRate']}% conv. rate.", TEXT_SUB, False),
    ("• Email & Referral deliver highest conversion", TEXT_MAIN, False),
    ("  efficiency (7.06% & 5.72% conv. rates).", TEXT_SUB, False),
    ("• /pricing (7.85%) & /products/pro-suite (6.45%)", TEXT_MAIN, False),
    ("  are top commercial growth engines.", TEXT_SUB, False),
    ("• /landing/summer-ads has 66.8% bounce & 1.35%", ROSE, False),
    ("  conv. rate — wasting Paid Ads spend.", TEXT_SUB, False),
    ("", TEXT_MAIN, False),
    ("STRATEGIC RECOMMENDATIONS", GREEN, True),
    ("1. Fix /landing/summer-ads speed & message match", TEXT_MAIN, False),
    ("   to cut Paid Ads bounce below 48%.", TEXT_SUB, False),
    ("2. Optimize Mobile checkout UX (Mobile is 48% of", TEXT_MAIN, False),
    ("   traffic but trails Desktop conversion by ~37%).", TEXT_SUB, False),
    ("3. Add prominent CTAs on /blog/analytics-guide", TEXT_MAIN, False),
    ("   routing readers to /pricing & /case-studies.", TEXT_SUB, False),
    ("4. Scale Referral & Email nurture sequences.", TEXT_MAIN, False),
]

y_cursor = 0.94
for txt, clr, is_hdr in insight_lines:
    if txt == "":
        y_cursor -= 0.025
        continue
    ax4d.text(0.04, y_cursor, txt, transform=ax4d.transAxes,
              color=clr, fontsize=9.2 if is_hdr else 8.4,
              fontweight="bold" if is_hdr else "normal", va="top")
    y_cursor -= 0.054 if is_hdr else 0.048

fig4_path = os.path.join(SCRIPT_DIR, "fig4_page_performance_insights.png")
plt.savefig(fig4_path, dpi=160, facecolor=BG_DARK)
plt.close(fig4)
print(f"[Saved] {fig4_path}")


# ============================================================================
# 5. EXPORT STANDALONE INTERACTIVE HTML BUSINESS INSIGHTS DASHBOARD
# ============================================================================
import json

# Prepare compact JSON payload aggregated by Month x TrafficSource x Device + Page Table
monthly_slice = df.groupby(["MonthOrder", "Month", "TrafficSource", "Device"]).agg(
    Sessions=("Sessions", "sum"),
    Users=("Users", "sum"),
    NewUsers=("NewUsers", "sum"),
    Pageviews=("Pageviews", "sum"),
    GoalCompletions=("GoalCompletions", "sum"),
    RevenueUSD=("RevenueUSD", "sum"),
    BounceWeighted=("BounceRate", lambda s: float(np.sum(s * df.loc[s.index, "Sessions"]))),
    DurWeighted=("AvgSessionDurationSec", lambda s: float(np.sum(s * df.loc[s.index, "Sessions"]))),
).reset_index()
monthly_records = monthly_slice.drop(columns=["MonthOrder"]).to_dict(orient="records")
pages_records = pages_df.to_dict(orient="records")

html_dashboard = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Website Traffic & Business Insights Dashboard</title>
<style>
  :root {{
    --bg: #0b0f19;
    --card: #131a2a;
    --card-alt: #192236;
    --border: #26324d;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #10b981;
    --amber: #f59e0b;
    --rose: #f43f5e;
    --violet: #8b5cf6;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    background: var(--bg);
    color: var(--text);
    padding: 24px 30px 48px;
    line-height: 1.5;
  }}
  header {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    padding-bottom: 20px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 22px;
  }}
  header h1 {{ font-size: 1.55rem; letter-spacing: 0.3px; }}
  header p {{ color: var(--muted); font-size: 0.9rem; margin-top: 4px; }}
  .filters {{ display: flex; gap: 12px; flex-wrap: wrap; align-items: center; }}
  .filter-group {{ display: flex; flex-direction: column; gap: 4px; }}
  .filter-group label {{ font-size: 0.72rem; text-transform: uppercase; color: var(--muted); font-weight: 700; letter-spacing: 0.6px; }}
  select {{
    background: var(--card);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 14px;
    font-size: 0.88rem;
    cursor: pointer;
    outline: none;
  }}
  select:focus {{ border-color: var(--accent); }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
    gap: 14px;
    margin-bottom: 22px;
  }}
  .kpi-card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
    position: relative;
    overflow: hidden;
  }}
  .kpi-card::before {{
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0; height: 3px;
    background: var(--bar-clr, var(--accent));
  }}
  .kpi-label {{ font-size: 0.75rem; text-transform: uppercase; color: var(--muted); font-weight: 700; letter-spacing: 0.6px; }}
  .kpi-val {{ font-size: 1.65rem; font-weight: 800; margin: 6px 0 4px; }}
  .kpi-sub {{ font-size: 0.8rem; color: var(--bar-clr, var(--accent)); font-weight: 600; }}
  .grid-2 {{
    display: grid;
    grid-template-columns: 1.45fr 1fr;
    gap: 18px;
    margin-bottom: 18px;
  }}
  .grid-equal {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 18px;
    margin-bottom: 18px;
  }}
  @media (max-width: 980px) {{
    .grid-2, .grid-equal {{ grid-template-columns: 1fr; }}
  }}
  .panel {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 20px;
  }}
  .panel h2 {{
    font-size: 1.02rem;
    margin-bottom: 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .panel h2 span {{ font-size: 0.78rem; color: var(--muted); font-weight: 500; }}
  canvas {{ width: 100%; height: 260px; display: block; }}
  .bar-list {{ display: flex; flex-direction: column; gap: 11px; margin-top: 6px; }}
  .bar-row {{ display: flex; flex-direction: column; gap: 4px; }}
  .bar-meta {{ display: flex; justify-content: space-between; font-size: 0.84rem; }}
  .bar-track {{ background: var(--card-alt); height: 9px; border-radius: 99px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 99px; transition: width 0.35s ease; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
  th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.5px; cursor: pointer; user-select: none; }}
  th:hover {{ color: var(--accent); }}
  tr:hover td {{ background: rgba(56, 189, 248, 0.05); }}
  .badge {{
    padding: 3px 9px;
    border-radius: 99px;
    font-size: 0.74rem;
    font-weight: 700;
    display: inline-block;
  }}
  .badge-high {{ background: rgba(16,185,129,0.16); color: #34d399; }}
  .badge-mod  {{ background: rgba(245,158,11,0.16); color: #fbbf24; }}
  .badge-low  {{ background: rgba(244,63,94,0.16);  color: #fb7185; }}
  .insights-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 14px;
    margin-top: 8px;
  }}
  .insight-item {{
    background: var(--card-alt);
    border-left: 3px solid var(--accent);
    padding: 13px 15px;
    border-radius: 8px;
  }}
  .insight-item h4 {{ font-size: 0.88rem; margin-bottom: 5px; color: var(--text); }}
  .insight-item p {{ font-size: 0.82rem; color: var(--muted); }}
</style>
</head>
<body>

<header>
  <div>
    <h1>Website Traffic &amp; Business Insights Dashboard</h1>
    <p>Interactive Analytics Suite (Jun &ndash; Nov 2026) &bull; Sessions, Sources, Engagement, Conversions &amp; Page Health</p>
  </div>
  <div class="filters">
    <div class="filter-group">
      <label for="sourceFilter">Traffic Source</label>
      <select id="sourceFilter">
        <option value="ALL">All Sources</option>
        <option value="Organic Search">Organic Search</option>
        <option value="Paid Ads">Paid Ads</option>
        <option value="Direct">Direct</option>
        <option value="Social Media">Social Media</option>
        <option value="Referral">Referral</option>
        <option value="Email">Email</option>
      </select>
    </div>
    <div class="filter-group">
      <label for="deviceFilter">Device Segment</label>
      <select id="deviceFilter">
        <option value="ALL">All Devices</option>
        <option value="Mobile">Mobile</option>
        <option value="Desktop">Desktop</option>
        <option value="Tablet">Tablet</option>
      </select>
    </div>
  </div>
</header>

<section class="kpi-grid" id="kpiContainer"></section>

<section class="grid-2">
  <div class="panel">
    <h2>Monthly Sessions &amp; Goal Completions Trend <span id="sliceLabel">All Traffic</span></h2>
    <canvas id="trendCanvas"></canvas>
  </div>
  <div class="panel">
    <h2>Traffic Channel Breakdown <span>Sessions &amp; Conv. Rate</span></h2>
    <div class="bar-list" id="channelBars"></div>
  </div>
</section>

<section class="grid-equal">
  <div class="panel">
    <h2>Conversion Funnel Progression <span>Session-to-Goal Drop-off</span></h2>
    <div class="bar-list" id="funnelBars"></div>
  </div>
  <div class="panel">
    <h2>Executive Recommendations <span>Data-Backed Growth Actions</span></h2>
    <div class="insights-grid">
      <div class="insight-item" style="border-left-color:#f43f5e">
        <h4>1. Overhaul /landing/summer-ads</h4>
        <p>66.8% bounce rate and 1.35% conversion rate indicate ad-to-page mismatch. Align headline offer and trim load time to unlock +350 goals.</p>
      </div>
      <div class="insight-item" style="border-left-color:#f59e0b">
        <h4>2. Close the Mobile Conversion Gap</h4>
        <p>Mobile generates 48% of sessions but converts ~37% lower than Desktop. Simplify mobile form fields and add one-tap payment options.</p>
      </div>
      <div class="insight-item" style="border-left-color:#10b981">
        <h4>3. Scale Email &amp; Referral Programs</h4>
        <p>Email (7.06% CR, 5.08 pages/session) and Referral (5.72% CR) deliver the highest intent users at the lowest bounce rates (&lt;34%).</p>
      </div>
      <div class="insight-item" style="border-left-color:#38bdf8">
        <h4>4. Funnel Blog Traffic to /pricing</h4>
        <p>/pricing converts at 7.85%. Embed contextual product comparison cards inside /blog/analytics-guide (36K sessions) to lift goal volume.</p>
      </div>
    </div>
  </div>
</section>

<section class="panel">
  <h2>High-Performing vs Low-Performing Pages <span>Click any column header to sort</span></h2>
  <div style="overflow-x:auto;">
    <table id="pagesTable">
      <thead>
        <tr>
          <th data-col="PagePath">Page Path</th>
          <th data-col="Category">Category</th>
          <th data-col="Sessions">Sessions</th>
          <th data-col="AvgTimeOnPageSec">Avg Time (s)</th>
          <th data-col="BounceRate">Bounce Rate</th>
          <th data-col="ExitRate">Exit Rate</th>
          <th data-col="ConversionRate">Conv. Rate</th>
          <th data-col="GoalCompletions">Goals</th>
          <th data-col="HealthScore">Health Score</th>
          <th data-col="PerformanceTier">Status</th>
        </tr>
      </thead>
      <tbody></tbody>
    </table>
  </div>
</section>

<script>
const RAW_DATA = {json.dumps(monthly_records)};
const PAGES_DATA = {json.dumps(pages_records)};
const COLORS = ["#38bdf8", "#10b981", "#8b5cf6", "#f59e0b", "#f43f5e", "#6366f1"];

let sortCol = "HealthScore";
let sortAsc = false;

function fmtInt(n) {{ return Math.round(n).toLocaleString(); }}

function updateDashboard() {{
  const src = document.getElementById("sourceFilter").value;
  const dev = document.getElementById("deviceFilter").value;
  document.getElementById("sliceLabel").textContent =
    (src === "ALL" ? "All Sources" : src) + " • " + (dev === "ALL" ? "All Devices" : dev);

  const filtered = RAW_DATA.filter(r =>
    (src === "ALL" || r.TrafficSource === src) &&
    (dev === "ALL" || r.Device === dev)
  );

  const totSess = filtered.reduce((a, r) => a + r.Sessions, 0);
  const totUsers = filtered.reduce((a, r) => a + r.Users, 0);
  const totNew = filtered.reduce((a, r) => a + r.NewUsers, 0);
  const totPV = filtered.reduce((a, r) => a + r.Pageviews, 0);
  const totGoals = filtered.reduce((a, r) => a + r.GoalCompletions, 0);
  const totRev = filtered.reduce((a, r) => a + r.RevenueUSD, 0);
  const wBounce = totSess ? filtered.reduce((a, r) => a + r.BounceWeighted, 0) / totSess : 0;
  const wDur = totSess ? filtered.reduce((a, r) => a + r.DurWeighted, 0) / totSess : 0;
  const pps = totSess ? totPV / totSess : 0;
  const conv = totSess ? (totGoals / totSess * 100) : 0;

  const mins = Math.floor(wDur / 60);
  const secs = String(Math.round(wDur % 60)).padStart(2, "0");

  const kpis = [
    {{ label: "Sessions", val: fmtInt(totSess), sub: fmtInt(totPV) + " Pageviews", clr: "#38bdf8" }},
    {{ label: "Unique Users", val: fmtInt(totUsers), sub: (totUsers ? (totNew/totUsers*100).toFixed(1) : 0) + "% New Visitors", clr: "#06b6d4" }},
    {{ label: "Bounce Rate", val: wBounce.toFixed(1) + "%", sub: wBounce < 45 ? "Healthy (<45%)" : "Needs Attention", clr: wBounce < 45 ? "#10b981" : "#f43f5e" }},
    {{ label: "Avg Session Duration", val: mins + "m " + secs + "s", sub: pps.toFixed(2) + " Pages / Session", clr: "#8b5cf6" }},
    {{ label: "Conversion Rate", val: conv.toFixed(2) + "%", sub: fmtInt(totGoals) + " Goal Completions", clr: "#f59e0b" }},
    {{ label: "Goal Revenue", val: "$" + (totRev/1000).toFixed(1) + "K", sub: "$" + (totGoals ? (totRev/totGoals).toFixed(2) : "0") + " / Goal", clr: "#f43f5e" }},
  ];

  document.getElementById("kpiContainer").innerHTML = kpis.map(k => `
    <div class="kpi-card" style="--bar-clr:${{k.clr}}">
      <div class="kpi-label">${{k.label}}</div>
      <div class="kpi-val">${{k.val}}</div>
      <div class="kpi-sub">${{k.sub}}</div>
    </div>
  `).join("");

  // Channel breakdown (filtered by Device only so comparison remains insightful)
  const devFiltered = RAW_DATA.filter(r => dev === "ALL" || r.Device === dev);
  const byChannel = {{}};
  devFiltered.forEach(r => {{
    if (!byChannel[r.TrafficSource]) byChannel[r.TrafficSource] = {{ s: 0, g: 0 }};
    byChannel[r.TrafficSource].s += r.Sessions;
    byChannel[r.TrafficSource].g += r.GoalCompletions;
  }});
  const chArr = Object.entries(byChannel).map(([k, v]) => ({{
    name: k, sessions: v.s, cr: v.s ? (v.g / v.s * 100) : 0
  }})).sort((a, b) => b.sessions - a.sessions);
  const maxCh = chArr.length ? chArr[0].sessions : 1;

  document.getElementById("channelBars").innerHTML = chArr.map((c, idx) => `
    <div class="bar-row" style="opacity:${{src === 'ALL' || src === c.name ? 1 : 0.38}}">
      <div class="bar-meta">
        <span><strong>${{c.name}}</strong></span>
        <span>${{fmtInt(c.sessions)}} sess &bull; <strong style="color:#10b981">${{c.cr.toFixed(2)}}% CR</strong></span>
      </div>
      <div class="bar-track">
        <div class="bar-fill" style="width:${{(c.sessions/maxCh*100).toFixed(1)}}%; background:${{COLORS[idx % COLORS.length]}}"></div>
      </div>
    </div>
  `).join("");

  // Funnel progression
  const engaged = Math.round(totSess * (1 - wBounce / 100));
  const product = Math.round(engaged * 0.62);
  const checkout = Math.round(product * 0.34);
  const stages = [
    {{ name: "1. Total Website Sessions", val: totSess, clr: "#38bdf8" }},
    {{ name: "2. Engaged Non-Bounce Sessions", val: engaged, clr: "#06b6d4" }},
    {{ name: "3. Product & Pricing Views", val: product, clr: "#8b5cf6" }},
    {{ name: "4. Checkout / Lead Form Started", val: checkout, clr: "#f59e0b" }},
    {{ name: "5. Completed Conversion Goals", val: totGoals, clr: "#10b981" }},
  ];
  document.getElementById("funnelBars").innerHTML = stages.map(st => {{
    const pct = totSess ? (st.val / totSess * 100) : 0;
    return `
      <div class="bar-row">
        <div class="bar-meta">
          <span>${{st.name}}</span>
          <span><strong>${{fmtInt(st.val)}}</strong> (${{pct.toFixed(1)}}%)</span>
        </div>
        <div class="bar-track">
          <div class="bar-fill" style="width:${{Math.max(2, pct).toFixed(1)}}%; background:${{st.clr}}"></div>
        </div>
      </div>
    `;
  }}).join("");

  drawTrendChart(filtered);
}}

function drawTrendChart(filtered) {{
  const months = ["Jun 2026", "Jul 2026", "Aug 2026", "Sep 2026", "Oct 2026", "Nov 2026"];
  const mData = months.map(m => {{
    const rows = filtered.filter(r => r.Month === m);
    return {{
      month: m.split(" ")[0],
      sessions: rows.reduce((a, r) => a + r.Sessions, 0),
      goals: rows.reduce((a, r) => a + r.GoalCompletions, 0),
    }};
  }});

  const canvas = document.getElementById("trendCanvas");
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = rect.width * dpr;
  canvas.height = rect.height * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);

  const W = rect.width, H = rect.height;
  ctx.clearRect(0, 0, W, H);

  const padL = 54, padR = 50, padT = 24, padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const maxS = Math.max(...mData.map(d => d.sessions), 100) * 1.15;
  const maxG = Math.max(...mData.map(d => d.goals), 10) * 1.25;

  // Gridlines
  ctx.strokeStyle = "#26324d";
  ctx.lineWidth = 1;
  ctx.setLineDash([4, 4]);
  for (let i = 0; i <= 4; i++) {{
    const y = padT + (plotH * i / 4);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(W - padR, y);
    ctx.stroke();

    const sVal = Math.round(maxS * (1 - i / 4));
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px Segoe UI, sans-serif";
    ctx.textAlign = "right";
    ctx.fillText(sVal >= 1000 ? (sVal/1000).toFixed(1) + "K" : sVal, padL - 8, y + 4);
  }}
  ctx.setLineDash([]);

  const stepX = plotW / mData.length;
  const barW = Math.min(44, stepX * 0.46);

  // Bars for Sessions
  mData.forEach((d, i) => {{
    const cx = padL + stepX * (i + 0.5);
    const bh = (d.sessions / maxS) * plotH;
    const x = cx - barW / 2;
    const y = padT + plotH - bh;

    const grad = ctx.createLinearGradient(0, y, 0, padT + plotH);
    grad.addColorStop(0, "rgba(56, 189, 248, 0.85)");
    grad.addColorStop(1, "rgba(56, 189, 248, 0.20)");
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.roundRect(x, y, barW, bh, [5, 5, 0, 0]);
    ctx.fill();

    ctx.fillStyle = "#94a3b8";
    ctx.font = "12px Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(d.month, cx, H - 10);
  }});

  // Line for Goals
  ctx.strokeStyle = "#10b981";
  ctx.lineWidth = 2.6;
  ctx.beginPath();
  mData.forEach((d, i) => {{
    const cx = padL + stepX * (i + 0.5);
    const gy = padT + plotH - (d.goals / maxG) * plotH;
    if (i === 0) ctx.moveTo(cx, gy);
    else ctx.lineTo(cx, gy);
  }});
  ctx.stroke();

  mData.forEach((d, i) => {{
    const cx = padL + stepX * (i + 0.5);
    const gy = padT + plotH - (d.goals / maxG) * plotH;
    ctx.fillStyle = "#10b981";
    ctx.beginPath();
    ctx.arc(cx, gy, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#f1f5f9";
    ctx.font = "bold 11px Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(fmtInt(d.goals) + " goals", cx, gy - 9);
  }});
}}

function renderPagesTable() {{
  const sorted = [...PAGES_DATA].sort((a, b) => {{
    const va = a[sortCol], vb = b[sortCol];
    if (typeof va === "string") return sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
    return sortAsc ? va - vb : vb - va;
  }});

  const tbody = document.querySelector("#pagesTable tbody");
  tbody.innerHTML = sorted.map(r => {{
    const cls = r.PerformanceTier === "High Performing" ? "badge-high"
              : (r.PerformanceTier === "Moderate" ? "badge-mod" : "badge-low");
    return `
      <tr>
        <td><strong>${{r.PagePath}}</strong></td>
        <td>${{r.Category}}</td>
        <td>${{fmtInt(r.Sessions)}}</td>
        <td>${{r.AvgTimeOnPageSec}}s</td>
        <td>${{r.BounceRate.toFixed(1)}}%</td>
        <td>${{r.ExitRate.toFixed(1)}}%</td>
        <td><strong>${{r.ConversionRate.toFixed(2)}}%</strong></td>
        <td>${{fmtInt(r.GoalCompletions)}}</td>
        <td><strong>${{r.HealthScore.toFixed(1)}}</strong></td>
        <td><span class="badge ${{cls}}">${{r.PerformanceTier}}</span></td>
      </tr>
    `;
  }}).join("");
}}

document.getElementById("sourceFilter").addEventListener("change", updateDashboard);
document.getElementById("deviceFilter").addEventListener("change", updateDashboard);
window.addEventListener("resize", updateDashboard);

document.querySelectorAll("#pagesTable th").forEach(th => {{
  th.addEventListener("click", () => {{
    const col = th.dataset.col;
    if (sortCol === col) sortAsc = !sortAsc;
    else {{ sortCol = col; sortAsc = false; }}
    renderPagesTable();
  }});
}});

renderPagesTable();
updateDashboard();
</script>
</body>
</html>
"""

html_path = os.path.join(SCRIPT_DIR, "business_dashboard.html")
with open(html_path, "w", encoding="utf-8") as f_html:
    f_html.write(html_dashboard)
print(f"[Saved] {html_path}")

print("\nAll CSV datasets, 4 PNG dashboards, and Interactive HTML Business Dashboard generated successfully!")

