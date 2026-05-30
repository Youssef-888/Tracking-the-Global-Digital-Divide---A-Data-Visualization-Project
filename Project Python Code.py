from functools import reduce
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

LINKS = {
    "broadband_total": "https://raw.githubusercontent.com/Youssef-888/Tracking-the-Global-Digital-Divide---A-Data-Visualization-Project/main/broadband_subscribers.xlsx",
    "cell_total": "https://raw.githubusercontent.com/Youssef-888/Tracking-the-Global-Digital-Divide---A-Data-Visualization-Project/main/cell_phones_total.xlsx",
    "gdp_growth": "https://raw.githubusercontent.com/Youssef-888/Tracking-the-Global-Digital-Divide---A-Data-Visualization-Project/main/gdp_total_yearly_growth.xlsx",
    "income_pc": "https://raw.githubusercontent.com/Youssef-888/Tracking-the-Global-Digital-Divide---A-Data-Visualization-Project/main/income_per_person_gdppercapita_ppp_inflation_adjusted.xlsx",
    "internet_pct": "https://raw.githubusercontent.com/Youssef-888/Tracking-the-Global-Digital-Divide---A-Data-Visualization-Project/main/internet_users.xlsx",
    "pc_total": "https://raw.githubusercontent.com/Youssef-888/Tracking-the-Global-Digital-Divide---A-Data-Visualization-Project/main/personal_computers_total.xlsx",
    "population": "https://raw.githubusercontent.com/Youssef-888/Tracking-the-Global-Digital-Divide---A-Data-Visualization-Project/main/population_total.xlsx",
}


def clean_number(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip().replace(",", "").replace("−", "-").replace("–", "-")
    mult = {"k": 1e3, "m": 1e6, "b": 1e9}.get(s[-1:].lower(), 1)
    s = s[:-1] if mult != 1 else s
    return pd.to_numeric(s, errors="coerce") * mult


def raw_github_link(url):
    url = url.strip()
    return url


def read_indicator(value_name, url):
    df = pd.read_excel(raw_github_link(url))
    df = df.rename(columns={df.columns[0]: "country"})

    for col in df.columns[1:]:
        df[col] = df[col].map(clean_number)

    df = df.melt(id_vars="country", var_name="year", value_name=value_name)
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    return df.dropna(subset=["year"])


def load_data():
    data = [read_indicator(name, url) for name, url in LINKS.items()]
    df = reduce(lambda left, right: left.merge(right, on=["country", "year"], how="outer"), data)
    df["cell_per100"] = df["cell_total"] / df["population"] * 100
    df["broadband_per100"] = df["broadband_total"] / df["population"] * 100
    df["pc_per100"] = df["pc_total"] / df["population"] * 100
    df["internet_users_total"] = df["internet_pct"] / 100 * df["population"]
    df["log_income"] = np.log10(df["income_pc"])
    return df


def money(x):
    return f"${x:,.0f}" if x >= 1000 else f"${x:.0f}"


def compact(x, _=None):
    if abs(x) >= 1e9:
        return f"{x / 1e9:.1f}B"
    if abs(x) >= 1e6:
        return f"{x / 1e6:.0f}M"
    if abs(x) >= 1e3:
        return f"{x / 1e3:.0f}k"
    return f"{x:.0f}"


def scatter_fit(ax, x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    ax.scatter(x, y, alpha=0.7, s=22)
    if len(x) > 1:
        m, b = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 100)
        ax.plot(xs, m * xs + b, linewidth=2)


def make_plots(df):
    d20 = df[df["year"].eq(2020)].copy()
    income_ticks = [500, 1000, 2000, 5000, 10000, 20000, 50000, 100000]

    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    vals = d20["internet_pct"].dropna()
    ax.hist(vals, bins=np.arange(0, 101, 10), edgecolor="white")
    ax.axvline(vals.median(), linestyle="--", linewidth=1.5)
    ax.text(vals.median() + 1, ax.get_ylim()[1] * 0.9, f"Median = {vals.median():.0f}%", fontsize=9)
    ax.set(title="S1. Distribution of Internet Use Across Countries (2020)", xlabel="Individuals using the internet (% of population)", ylabel="Number of countries", xlim=(0, 100))
    fig.tight_layout()

    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.hist(d20["income_pc"].dropna(), bins=20, edgecolor="white")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: money(x)))
    ax.set(title="S2. Distribution of Income per Person (2020)", xlabel="Income per person, PPP-adjusted (log scale)", ylabel="Number of countries")
    fig.tight_layout()

    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    box_data = [d20[col].dropna() for col in ["internet_pct", "cell_per100", "broadband_per100"]]
    labels = ["Internet users %", "Mobile subscriptions\nper 100 people", "Broadband subscriptions\nper 100 people"]
    bp = ax.boxplot(box_data, tick_labels=labels, patch_artist=True, showfliers=False)
    for box in bp["boxes"]:
        box.set_alpha(0.6)
    ax.set(title="S3. Cross-country Spread of Key Connectivity Measures (2020)", ylabel="Rate")
    fig.tight_layout()

    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    top = d20.nlargest(10, "internet_users_total").sort_values("internet_users_total")
    ax.barh(top["country"], top["internet_users_total"])
    ax.xaxis.set_major_formatter(FuncFormatter(compact))
    ax.set(title="S4. Countries with the Largest Number of Internet Users (2020)", xlabel="Estimated internet users")
    fig.tight_layout()

    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    top = d20[d20["population"] >= 1_000_000].nlargest(10, "broadband_per100").sort_values("broadband_per100")
    ax.barh(top["country"], top["broadband_per100"])
    ax.set(title="S5. Highest Fixed-Broadband Penetration (2020, population >= 1M)", xlabel="Broadband subscriptions per 100 people")
    fig.tight_layout()

    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    sub = d20[["log_income", "internet_pct"]].dropna()
    scatter_fit(ax, sub["log_income"], sub["internet_pct"])
    ax.set_xticks(np.log10(income_ticks))
    ax.set_xticklabels([money(x) for x in income_ticks])
    ax.text(0.02, 0.95, f"r = {sub['log_income'].corr(sub['internet_pct']):.2f}", transform=ax.transAxes, va="top")
    ax.set(title="R1. Income and Internet Adoption Are Strongly Linked (2020)", xlabel="Income per person, PPP-adjusted (log10 scale)", ylabel="Internet users (% of population)")
    fig.tight_layout()

    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    sub = d20[["cell_per100", "internet_pct"]].dropna().query("cell_per100 < 300")
    scatter_fit(ax, sub["cell_per100"], sub["internet_pct"])
    ax.text(0.02, 0.95, f"r = {sub['cell_per100'].corr(sub['internet_pct']):.2f}", transform=ax.transAxes, va="top")
    ax.set(title="R3. More Mobile Subscriptions Do Not Automatically Mean More Internet Use (2020)", xlabel="Mobile subscriptions per 100 people", ylabel="Internet users (% of population)")
    fig.tight_layout()

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    s = df.groupby("year")["internet_pct"].median().dropna().loc[1990:]
    ax.plot(s.index, s.values, linewidth=2)
    ax.set(title="T1. The Median Country Moved from Offline to Mostly Online (1990-2020)", xlabel="Year", ylabel="Median internet users (% of population)", xlim=(1990, 2020), ylim=(0, 100))
    fig.tight_layout()

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    s = df.groupby("year")["cell_per100"].median().dropna().loc[1990:]
    ax.plot(s.index, s.values, linewidth=2)
    ax.axhline(100, linestyle="--", linewidth=1)
    ax.set(title="T2. Mobile Diffusion Became Near-Universal (1990-2020)", xlabel="Year", ylabel="Median mobile subscriptions per 100 people", xlim=(1990, 2020))
    fig.tight_layout()

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    s = df.groupby("year")["broadband_per100"].median().dropna().loc[1998:]
    ax.plot(s.index, s.values, linewidth=2)
    ax.set(title="T3. Fixed Broadband Grew, But Much More Slowly (1998-2020)", xlabel="Year", ylabel="Median broadband subscriptions per 100 people", xlim=(1998, 2020))
    fig.tight_layout()


df = load_data()
make_plots(df)
plt.show()