"""
Live Institutional Money Tracker — NSE
Streamlit app. Polls NSE's public website APIs during market hours:
  • Block & bulk deals (named institutional trades) as they print
  • Big-money stocks: top traded value + volume spikes, with delivery %
  • FII / DII cash-market totals the moment NSE publishes them (~6–7 pm IST)

Information only — not investment advice.
"""
from __future__ import annotations

import os
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests
import streamlit as st

IST = timezone(timedelta(hours=5, minutes=30))
REFRESH_SECONDS = int(os.environ.get("REFRESH_SECONDS", "30"))
BASE = "https://www.nseindia.com"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-IN,en;q=0.9",
    "Referer": "https://www.nseindia.com/market-data/live-equity-market",
}

# ----------------------------------------------------------------- NSE client


def _proxy() -> dict | None:
    """Optional Indian proxy, set as NSE_PROXY in Streamlit secrets or env."""
    p = None
    try:
        p = st.secrets.get("NSE_PROXY")
    except Exception:
        pass
    p = p or os.environ.get("NSE_PROXY")
    return {"http": p, "https": p} if p else None


@st.cache_resource(ttl=600)
def nse_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(HEADERS)
    proxies = _proxy()
    if proxies:
        s.proxies.update(proxies)
    # NSE sets the cookies its API needs on the first page visit.
    s.get(BASE, timeout=10)
    s.get(BASE + "/market-data/live-equity-market", timeout=10)
    return s


def nse_get(path: str):
    """GET an NSE API path; retry once with fresh cookies."""
    for attempt in range(2):
        s = nse_session()
        r = s.get(BASE + path, timeout=12)
        if r.status_code == 200 and r.text.strip().startswith(("{", "[")):
            return r.json()
        nse_session.clear()
        time.sleep(1)
    raise RuntimeError(f"NSE returned {r.status_code} for {path}")


# ------------------------------------------------------------ classification

PROP_DESKS = (
    "GRAVITON", "JUMP TRADING", "IRAGE", "MICROCURVES", "QE SECURITIES", "HRTI",
    "NK SECURITIES", "ALPHAGREP", "TOWER RESEARCH", "SILVERLEAF", "PURE BROKING",
    "JAINAM", "SHARE INDIA", "DOLAT", "MANSI SHARE", "JUNOMONETA", "MATHISYS",
    "BOFA SECURITIES INDIA", "VIRTU", "PLUTUS", "XTX", "QUADEYE", "SPRINGBOARD",
)
DOMESTIC = (
    "MUTUAL FUND", " MF", "LIFE INSURANCE", "INSURANCE", "LIC OF INDIA",
    "PENSION", "NPS TRUST", "EPFO", "AMC", "ASSET MANAGEMENT", "PMS",
    "ALTERNATIVE INVESTMENT", " AIF",
)
FOREIGN = (
    "SOCIETE GENERALE", "GOLDMAN", "MORGAN STANLEY", "BNP PARIBAS", "CITIGROUP",
    "NOMURA", "JPMORGAN", "J P MORGAN", "MERRILL", "BOFA", "VANGUARD", "BLACKROCK",
    "GOVERNMENT OF SINGAPORE", "MONETARY AUTHORITY", "NORGES", "ABU DHABI",
    "FIDELITY", "UBS", "HSBC", "BARCLAYS", "CLSA", "MACQUARIE", "COPTHALL",
    "SMALLCAP WORLD", "SMALL CAP WORLD", "GQG", "ODI", "MAURITIUS", "SINGAPORE",
    "CAYMAN", "LP", "PTE", "MASTER FUND", "PEAK XV", "ELEVATION", "TEMASEK",
    "CANADA PENSION", "CPPIB", "WARBURG", "BLACKSTONE", "TPG", "KKR", "CARLYLE",
)
INSTITUTION_HINTS = ("FUND", "CAPITAL", "INVESTMENT", "TRUST", "BANK", "PARTNERS",
                     "HOLDINGS", "SECURITIES", "ASSET", "ADVISORS", "LIMITED", "LTD")


def classify(client: str) -> str:
    c = f" {str(client).upper()} "
    if any(p in c for p in PROP_DESKS):
        return "Prop/HFT desk"
    if any(d in c for d in DOMESTIC):
        return "Indian institution"
    if any(f in c for f in FOREIGN):
        return "Foreign institution"
    if any(h in c for h in INSTITUTION_HINTS):
        return "Other entity"
    return "Individual"


# ------------------------------------------------------------- data fetchers


def _num(s):
    return pd.to_numeric(pd.Series(s).astype(str).str.replace(",", ""), errors="coerce")


@st.cache_data(ttl=REFRESH_SECONDS, show_spinner=False)
def fetch_deals() -> pd.DataFrame:
    j = nse_get("/api/snapshot-capital-market-largedeal")
    frames = []
    for key, kind in (("BLOCK_DEALS_DATA", "Block"), ("BULK_DEALS_DATA", "Bulk")):
        rows = j.get(key) or []
        if rows:
            df = pd.DataFrame(rows)
            df["deal"] = kind
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"clientName": "client", "buySell": "side", "watp": "price"})
    df["qty"] = _num(df.get("qty"))
    df["price"] = _num(df.get("price"))
    df["value_cr"] = (df["qty"] * df["price"] / 1e7).round(2)
    df["side"] = df["side"].astype(str).str.upper().str.strip()
    df["who"] = df["client"].map(classify)
    return df


@st.cache_data(ttl=REFRESH_SECONDS, show_spinner=False)
def fetch_most_active() -> pd.DataFrame:
    j = nse_get("/api/live-analysis-most-active-securities?index=value")
    df = pd.DataFrame(j.get("data") or [])
    if df.empty:
        return df
    df["value_cr"] = (_num(df.get("totalTradedValue")) / 1e7).round(1)
    df["chg_pct"] = _num(df.get("pChange")).round(2)
    df["ltp"] = _num(df.get("lastPrice"))
    return df[["symbol", "ltp", "chg_pct", "value_cr"]]


@st.cache_data(ttl=REFRESH_SECONDS, show_spinner=False)
def fetch_volume_spurts() -> pd.DataFrame:
    j = nse_get("/api/live-analysis-volume-gainers")
    df = pd.DataFrame(j.get("data") or [])
    if df.empty:
        return df
    out = pd.DataFrame({"symbol": df["symbol"]})
    out["ltp"] = _num(df.get("ltp", df.get("lastPrice")))
    out["chg_pct"] = _num(df.get("pChange", df.get("perChange"))).round(2)
    vol = _num(df.get("volume"))
    avg = _num(df.get("week1AvgVolume", df.get("week2AvgVolume")))
    out["vol_x_avg"] = (vol / avg).round(1)
    return out.sort_values("vol_x_avg", ascending=False)


@st.cache_data(ttl=300, show_spinner=False)
def fetch_delivery(symbol: str) -> float | None:
    try:
        j = nse_get(f"/api/quote-equity?symbol={requests.utils.quote(symbol)}&section=trade_info")
        return float(j["securityWiseDP"]["deliveryToTradedQuantity"])
    except Exception:
        return None


@st.cache_data(ttl=120, show_spinner=False)
def fetch_fii_dii() -> pd.DataFrame:
    j = nse_get("/api/fiidiiTradeReact")
    df = pd.DataFrame(j)
    for c in ("buyValue", "sellValue", "netValue"):
        df[c] = _num(df[c])
    return df


@st.cache_data(ttl=60, show_spinner=False)
def market_status() -> str:
    try:
        j = nse_get("/api/marketStatus")
        for m in j.get("marketState", []):
            if m.get("market") == "Capital Market":
                return m.get("marketStatus", "Unknown")
    except Exception:
        pass
    now = datetime.now(IST)
    open_ = now.weekday() < 5 and (9, 15) <= (now.hour, now.minute) < (15, 30)
    return "Open" if open_ else "Closed"


# ---------------------------------------------------------------------- UI

st.set_page_config(page_title="Live institutional money tracker", page_icon="📈", layout="wide")
st.markdown(
    """
    <style>
      .block-container{padding-top:1.2rem;padding-bottom:2rem;max-width:1100px}
      [data-testid="stMetricValue"]{font-size:1.4rem}
      .small{color:#888;font-size:.8rem}
    </style>
    """,
    unsafe_allow_html=True,
)


def fmt_cr(v: float) -> str:
    sign = "+" if v >= 0 else "-"
    return f"{sign}₹{abs(v):,.0f} cr"


def show_error(what: str, e: Exception):
    st.warning(
        f"Couldn't reach NSE for {what}. NSE often blocks cloud servers outside India. "
        "Set an Indian proxy as NSE_PROXY in the app's secrets, or run the app on a computer in India. "
        f"({type(e).__name__})"
    )


def top_by_stock(df: pd.DataFrame, side: str) -> pd.DataFrame:
    d = df[(df["side"] == side) & df["who"].isin(["Indian institution", "Foreign institution"])]
    if d.empty:
        return d
    g = (d.groupby("symbol")
           .agg(value_cr=("value_cr", "sum"), who=("who", lambda s: ", ".join(sorted(set(s)))),
                buyers=("client", lambda s: ", ".join(list(dict.fromkeys(s))[:3])))
           .sort_values("value_cr", ascending=False).head(5).reset_index())
    g["value_cr"] = g["value_cr"].round(1)
    return g


@st.fragment(run_every=REFRESH_SECONDS)
def live_board():
    now = datetime.now(IST)
    status = market_status()
    c1, c2 = st.columns([3, 1])
    c1.markdown(f"**Market:** {status} &nbsp;·&nbsp; updated {now:%d %b %Y, %H:%M:%S} IST")
    if c2.button("Refresh now", width="stretch"):
        st.cache_data.clear()

    tab1, tab2, tab3 = st.tabs(["Institutional deals", "Big-money stocks", "FII / DII"])

    # ---- Deals
    with tab1:
        try:
            deals = fetch_deals()
        except Exception as e:
            show_error("block/bulk deals", e)
            deals = pd.DataFrame()
        if deals.empty:
            st.info("No block or bulk deals published yet today. Block deals print in the "
                    "8:45–9:00 am and 2:05–2:20 pm windows; bulk deals mostly after the close.")
        else:
            inst = deals[deals["who"].isin(["Indian institution", "Foreign institution"])]
            buy_v = inst.loc[inst["side"] == "BUY", "value_cr"].sum()
            sell_v = inst.loc[inst["side"] == "SELL", "value_cr"].sum()
            m1, m2, m3 = st.columns(3)
            m1.metric("Institutional buying", f"₹{buy_v:,.0f} cr")
            m2.metric("Institutional selling", f"₹{sell_v:,.0f} cr")
            m3.metric("Deals today", len(deals))

            b, s = st.columns(2)
            with b:
                st.subheader("🟢 Top 5 bought")
                t = top_by_stock(deals, "BUY")
                st.dataframe(t, hide_index=True, width="stretch",
                             column_config={"value_cr": st.column_config.NumberColumn("₹ cr", format="%.1f"),
                                            "symbol": "Stock", "who": "Type", "buyers": "Buyers"})
            with s:
                st.subheader("🔴 Top 5 sold")
                t = top_by_stock(deals, "SELL")
                st.dataframe(t, hide_index=True, width="stretch",
                             column_config={"value_cr": st.column_config.NumberColumn("₹ cr", format="%.1f"),
                                            "symbol": "Stock", "who": "Type", "buyers": "Sellers"})

            with st.expander("All deals today"):
                show_prop = st.toggle("Include prop/HFT desks and individuals", value=False)
                view = deals if show_prop else inst
                st.dataframe(
                    view[["deal", "symbol", "client", "who", "side", "qty", "price", "value_cr"]]
                    .sort_values("value_cr", ascending=False),
                    hide_index=True, width="stretch",
                )
            st.caption("Institution type is guessed from the client name. Prop and HFT desks "
                       "are excluded because they buy and sell the same day.")

    # ---- Big money stocks
    with tab2:
        try:
            ma = fetch_most_active()
            st.subheader("Highest traded value right now")
            if ma.empty:
                st.info("No live trading data yet.")
            else:
                top = ma.head(10).copy()
                top["delivery_pct"] = [fetch_delivery(s) for s in top["symbol"]]
                st.dataframe(
                    top, hide_index=True, width="stretch",
                    column_config={
                        "symbol": "Stock", "ltp": "Price",
                        "chg_pct": st.column_config.NumberColumn("Change %", format="%.2f"),
                        "value_cr": st.column_config.NumberColumn("Traded ₹ cr", format="%.0f"),
                        "delivery_pct": st.column_config.NumberColumn("Delivery %", format="%.1f"),
                    },
                )
                st.caption("High traded value with high delivery % (shares actually taken "
                           "into demat, not squared off) usually points to large, longer-term buyers.")
        except Exception as e:
            show_error("most active stocks", e)

        try:
            vs = fetch_volume_spurts()
            st.subheader("Unusual volume spikes")
            if vs.empty:
                st.info("No volume spikes yet.")
            else:
                st.dataframe(
                    vs.head(10), hide_index=True, width="stretch",
                    column_config={
                        "symbol": "Stock", "ltp": "Price",
                        "chg_pct": st.column_config.NumberColumn("Change %", format="%.2f"),
                        "vol_x_avg": st.column_config.NumberColumn("Volume vs 1-week avg", format="%.1f×"),
                    },
                )
                st.caption("Price up on a big volume spike = buying pressure; price down = selling pressure.")
        except Exception as e:
            show_error("volume spikes", e)

    # ---- FII / DII
    with tab3:
        try:
            fd = fetch_fii_dii()
            day = fd["date"].iloc[0] if "date" in fd else ""
            st.subheader(f"Cash market, {day}")
            cols = st.columns(len(fd))
            for col, (_, r) in zip(cols, fd.iterrows()):
                name = "FII / FPI" if "FII" in str(r["category"]).upper() else "DII"
                col.metric(name, fmt_cr(r["netValue"]),
                           help=f"Bought ₹{r['buyValue']:,.0f} cr · Sold ₹{r['sellValue']:,.0f} cr")
            st.caption("NSE releases these provisional totals around 6–7 pm IST each trading day. "
                       "Until then this shows the previous session.")
        except Exception as e:
            show_error("FII/DII data", e)


st.title("📈 Live institutional money tracker")
st.markdown('<span class="small">NSE cash market · refreshes every '
            f'{REFRESH_SECONDS}s · information only, not investment advice</span>',
            unsafe_allow_html=True)
live_board()

with st.expander("What \"live\" means here"):
    st.markdown(
        "- **Deals:** block and bulk deals are the only trades where NSE names the buyer and seller. "
        "They appear here as soon as NSE publishes them.\n"
        "- **Big-money stocks:** live traded value and volume spikes show where large money is moving "
        "during the day, but not who is moving it.\n"
        "- **FII/DII:** NSE publishes these once a day, in the evening. Nobody gets intraday FII/DII "
        "figures by stock; tools that claim to are estimating."
    )
