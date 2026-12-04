# Website Traffic Analysis & Business Insights Dashboard

**Project 2 — Data Analytics with Python**  
**Reference:** [YouTube Project Overview](https://www.youtube.com/watch?v=VVsiQIwcEKc)

---

## Project Objectives Covered
1. **Analyze website traffic dataset**: 6 months of daily multi-channel traffic (`300,001` sessions, `245,944` unique users, `42.30%` weighted bounce rate, missing-value imputation, and campaign spike detection).
2. **Identify top traffic sources**: Volume, audience share, bounce rate, and conversion comparison across **Organic Search**, **Paid Ads**, **Direct**, **Social Media**, **Referral**, and **Email**.
3. **Evaluate user engagement metrics**: Average session duration (`3m 47s`), pages per session (`3.79`), device-by-channel engagement heatmaps, and weekly traffic rhythms.
4. **Track conversion rates and goal completions**: `12,740` total goal completions (`4.25%` conversion rate, `$827.1K` attributed revenue) across a 5-stage conversion funnel and 4 goal categories.
5. **Identify high-performing and low-performing pages**: Composite Page Health Score (`0–100`) and Traffic-vs-Conversion Strategy Matrix across 10 key website paths.
6. **Business Insights Dashboard**: 4 high-resolution dark-themed PNG dashboards + a standalone interactive HTML dashboard (`business_dashboard.html`) with live Traffic Source and Device filters.

---

## Folder Contents (`syn intern 2/`)
- `website_traffic_analysis.py` — End-to-end Python analytics, preprocessing, PNG dashboard generator, and interactive HTML exporter.
- `business_dashboard.html` — Interactive standalone web dashboard (open directly in any browser; works 100% offline).
- `website_traffic_daily.csv` — Cleaned daily traffic dataset (3,294 channel-device-day records).
- `page_performance_summary.csv` — Page-level performance & health score summary (10 pages).
- `fig1_executive_dashboard.png` — Executive KPIs, daily session trend, anomalies, channel share, user mix, and device conversion split.
- `fig2_traffic_sources_engagement.png` — Source comparison, bounce benchmarks, engagement quadrant, session duration spread, and Source × Device heatmap.
- `fig3_conversions_goals.png` — 5-stage funnel, source conversion efficiency, goal mix, weekly conversion trend, and engagement correlation (`r = 0.75`).
- `fig4_page_performance_insights.png` — Page Health Score ranking, Strategy Matrix, Bounce/Exit friction audit, and strategic recommendations.

---

## How to Run
```powershell
cd "c:\Users\moumi\OneDrive\Desktop\syn intern 1\syn intern 2"
python website_traffic_analysis.py
```
To explore interactively, double-click **`business_dashboard.html`** to open it in Chrome, Edge, or Firefox.
