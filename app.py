"""
Live Institutional Money Tracker — NSE
Streamlit app. Polls NSE's public website APIs during market hours:
  • Block & bulk deals (named institutional trades) as they print
  • Big-money stocks: top traded value + volume spikes, with delivery %
  • FII / DII cash-market totals the moment NSE publishes them (~6–7 pm IST)
  • Hover (or tap) any stock in a table to see its intraday price chart

Information only — not investment advice.
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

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
    if s is None:
        return pd.Series(dtype="float64")
    s = pd.Series(s)
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False).str.strip()
                         .replace({"": None, "-": None, "None": None, "nan": None}), errors="coerce")


def _pick(df: pd.DataFrame, *names):
    """First column that exists and has at least one number in it."""
    for n in names:
        if n in df.columns:
            v = _num(df[n])
            if v.notna().any():
                return v.reset_index(drop=True)
    return pd.Series([float("nan")] * len(df))


def _rows(j) -> list:
    """NSE wraps rows differently per endpoint: find the list of records."""
    if isinstance(j, list):
        return j
    if isinstance(j, dict):
        for k in ("data", "Data", "rows"):
            v = j.get(k)
            if isinstance(v, list):
                return v
            if isinstance(v, dict):
                for vv in v.values():
                    if isinstance(vv, list):
                        return vv
        for v in j.values():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                return v
            if isinstance(v, dict):
                inner = v.get("data")
                if isinstance(inner, list):
                    return inner
    return []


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
    df = pd.DataFrame(_rows(nse_get("/api/live-analysis-most-active-securities?index=value")))
    if df.empty or "symbol" not in df.columns:
        return pd.DataFrame()
    out = pd.DataFrame({"symbol": df["symbol"].astype(str).str.strip().reset_index(drop=True)})
    out["ltp"] = _pick(df, "lastPrice", "ltp", "ltP", "closePrice")
    out["chg_pct"] = _pick(df, "pChange", "perChange", "pchange", "netPrice").round(2)
    val = _pick(df, "totalTradedValue", "tradedValue", "turnover", "totalTurnover", "value")
    med = val.median()
    if pd.notna(med) and med > 1e6:        # rupees
        val = val / 1e7
    elif pd.notna(med) and med > 2e3:      # lakhs
        val = val / 100
    out["value_cr"] = val.round(1)         # otherwise already in crores
    return out.dropna(subset=["value_cr"]).sort_values("value_cr", ascending=False).reset_index(drop=True)


@st.cache_data(ttl=REFRESH_SECONDS, show_spinner=False)
def fetch_volume_spurts() -> pd.DataFrame:
    df = pd.DataFrame(_rows(nse_get("/api/live-analysis-volume-gainers")))
    if df.empty or "symbol" not in df.columns:
        return pd.DataFrame()
    out = pd.DataFrame({"symbol": df["symbol"].astype(str).str.strip().reset_index(drop=True)})
    out["ltp"] = _pick(df, "ltp", "lastPrice", "ltP")
    out["chg_pct"] = _pick(df, "pChange", "perChange", "pchange").round(2)
    ratio = _pick(df, "week1volChange", "week1VolChange", "volChange", "times")
    if ratio.isna().all():
        ratio = _pick(df, "volume", "totalTradedVolume") / _pick(df, "week1AvgVolume", "week2AvgVolume", "avgVolume")
    out["vol_x_avg"] = ratio.round(1)
    out = out.dropna(subset=["vol_x_avg"])
    return out.sort_values("vol_x_avg", ascending=False).reset_index(drop=True)


@st.cache_data(ttl=REFRESH_SECONDS, show_spinner=False)
def raw_sample(path: str) -> dict:
    """First record of an NSE response, for the data check panel."""
    try:
        r = _rows(nse_get(path))
        return {"rows": len(r), "first": r[0] if r else None}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:200]}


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
    df = pd.DataFrame(_rows(j))
    if df.empty:
        return df
    for c in ("buyValue", "sellValue", "netValue"):
        df[c] = _num(df[c]).values if c in df.columns else float("nan")
    if df["netValue"].isna().all():
        df["netValue"] = df["buyValue"] - df["sellValue"]
    return df.dropna(subset=["netValue"]).reset_index(drop=True)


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



YAHOO_HEADERS = {"User-Agent": HEADERS["User-Agent"], "Accept": "application/json"}


def _thin(pts: list, n: int = 150) -> list:
    if len(pts) > n:
        step = len(pts) / n
        pts = [pts[int(i * step)] for i in range(n)] + [pts[-1]]
    return pts


def _nse_line(sess, symbol: str) -> list:
    """NSE intraday line as [[epoch_ms, price], ...] in true UTC epoch."""
    if sess is None:
        return []
    r = sess.get(f"{BASE}/api/chart-databyindex?index={requests.utils.quote(symbol)}EQN", timeout=10)
    j = r.json()
    pts = j.get("grapthData") or j.get("graphData") or []
    pts = [[int(p[0]), float(p[1])] for p in pts if p and len(p) > 1 and p[1] is not None]
    if pts and datetime.fromtimestamp(pts[0][0] / 1000, timezone.utc).hour >= 9:
        # NSE stamps IST clock time as if it were UTC; shift to real epoch.
        pts = [[t - 19_800_000, v] for t, v in pts]
    return pts


def _yahoo_line(symbol: str) -> list:
    """Backup source: Yahoo Finance 5-minute bars for the latest session."""
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/"
           f"{requests.utils.quote(symbol + '.NS')}?range=5d&interval=5m")
    r = requests.get(url, headers=YAHOO_HEADERS, timeout=10)
    res = r.json()["chart"]["result"][0]
    ts = res.get("timestamp") or []
    closes = res["indicators"]["quote"][0].get("close") or []
    pts = [[int(t) * 1000, float(c)] for t, c in zip(ts, closes) if c is not None]
    if not pts:
        return []
    last_day = datetime.fromtimestamp(pts[-1][0] / 1000, IST).date()
    return [p for p in pts if datetime.fromtimestamp(p[0] / 1000, IST).date() == last_day]


def _intraday(sess, symbol: str) -> dict:
    """Latest session's price line for one stock: NSE first, Yahoo Finance as backup."""
    for src, fn in (("NSE", lambda: _nse_line(sess, symbol)), ("Yahoo Finance", lambda: _yahoo_line(symbol))):
        try:
            pts = fn()
            if len(pts) > 1:
                return {"pts": _thin(pts), "src": src}
        except Exception:
            continue
    return {"pts": [], "src": ""}


@st.cache_data(ttl=60, show_spinner=False)
def charts_for(symbols: tuple) -> dict:
    """Price lines for up to 40 stocks, fetched in parallel."""
    syms = list(dict.fromkeys(s for s in symbols if s))[:40]
    try:
        sess = nse_session()
    except Exception:
        sess = None
    with ThreadPoolExecutor(max_workers=6) as ex:
        return dict(zip(syms, ex.map(lambda s: _intraday(sess, s), syms)))

# ---------------------------------------------------------------------- UI

st.set_page_config(page_title="Live institutional money tracker", page_icon="📈", layout="wide")


def theme_type() -> str:
    try:
        return st.context.theme.type or "light"
    except Exception:
        return "light"


DARK = theme_type() == "dark"
PAL = {
    "bg": "#0e1117" if DARK else "#ffffff",
    "panel": "#161b26" if DARK else "#f7f8fa",
    "fg": "#e8eaed" if DARK else "#1b1f24",
    "muted": "#9aa3ae" if DARK else "#667085",
    "line": "#2a3140" if DARK else "#e4e7ec",
    "up": "#22c55e" if DARK else "#16a34a",
    "down": "#f05252" if DARK else "#dc2626",
    "accent": "#60a5fa" if DARK else "#2563eb",
    "hover": "#1d2433" if DARK else "#eef2f7",
}
PLOTLY_TEMPLATE = "plotly_dark" if DARK else "plotly_white"

st.markdown(
    f"""
    <style>
      .block-container{{padding-top:1.2rem;padding-bottom:2rem;max-width:1150px}}
      [data-testid="stMetric"]{{background:{PAL['panel']};border:1px solid {PAL['line']};
        border-radius:12px;padding:12px 14px}}
      [data-testid="stMetricValue"]{{font-size:1.45rem}}
      .small{{color:{PAL['muted']};font-size:.82rem}}
      .pill{{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.8rem;
        font-weight:600;margin-right:6px}}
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


def short_type(s: str) -> str:
    parts = []
    if "Indian" in s:
        parts.append("Indian")
    if "Foreign" in s:
        parts.append("Foreign")
    return " + ".join(parts)


def top_by_stock(df: pd.DataFrame, side: str) -> pd.DataFrame:
    d = df[(df["side"] == side) & df["who"].isin(["Indian institution", "Foreign institution"])]
    if d.empty:
        return d
    g = (d.groupby("symbol")
           .agg(value_cr=("value_cr", "sum"),
                who=("who", lambda s: short_type(", ".join(set(s)))),
                names=("client", lambda s: ", ".join(list(dict.fromkeys(s))[:3])))
           .sort_values("value_cr", ascending=False).head(5).reset_index())
    g["value_cr"] = g["value_cr"].round(1)
    return g


def style_fig(fig, height=320):
    fig.update_layout(
        template=PLOTLY_TEMPLATE, height=height, margin=dict(l=8, r=8, t=36, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=12), legend=dict(orientation="h", y=1.08, x=0),
        hoverlabel=dict(font_size=12),
    )
    return fig


def show_fig(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# ------------------------------------------------- table with hover charts

HOVER_TABLE_JS = r"""
<div id="wrap"><table id="t"><thead><tr id="h"></tr></thead><tbody id="b"></tbody></table>
<div id="card" hidden><div class="ch"><span id="cs"></span><span id="cp"></span></div>
<div id="cc" class="sub"></div><svg id="sv" role="img" aria-label="Intraday price chart"></svg>
<div class="ft"><span id="t0"></span><span id="hl"></span><span id="t1"></span></div></div></div>
<script>
const D = __DATA__, P = __PAL__;
const ptsOf = sym => ((D.charts[sym] || {}).pts) || [];
const root = document.documentElement;
Object.entries(P).forEach(([k, v]) => root.style.setProperty('--' + k, v));
const fmt = {
  cr: v => v == null ? '–' : '₹' + Number(v).toLocaleString('en-IN', {maximumFractionDigits: 1}) + ' cr',
  scr: v => v == null ? '–' : (v >= 0 ? '+' : '-') + '₹' + Math.abs(v).toLocaleString('en-IN', {maximumFractionDigits: 0}) + ' cr',
  pct: v => v == null ? '–' : (v >= 0 ? '+' : '') + Number(v).toFixed(2) + '%',
  dpct: v => v == null ? '–' : Number(v).toFixed(1) + '%',
  price: v => v == null ? '–' : '₹' + Number(v).toLocaleString('en-IN', {maximumFractionDigits: 2}),
  x: v => v == null ? '–' : Number(v).toFixed(1) + '×',
  text: v => v == null ? '' : String(v),
};
const h = document.getElementById('h'), b = document.getElementById('b');
D.cols.forEach(c => { const th = document.createElement('th'); th.textContent = c.label; th.className = c.align || ''; h.append(th); });
const maxOf = {};
D.cols.filter(c => c.bar).forEach(c => { maxOf[c.key] = Math.max(1e-9, ...D.rows.map(r => Math.abs(r[c.key] || 0))); });
D.rows.forEach(r => {
  const tr = document.createElement('tr'); tr.dataset.sym = r[D.key];
  D.cols.forEach(c => {
    const td = document.createElement('td'); td.className = c.align || '';
    const v = r[c.key];
    if (c.key === D.key) {
      const s = document.createElement('span'); s.className = 'sym'; s.textContent = v;
      const pts = ptsOf(v);
      td.append(s);
      if (pts.length > 1) td.append(spark(pts));
    } else if (c.pill) {
      String(v || '').split(' + ').filter(Boolean).forEach(p => {
        const s = document.createElement('span'); s.className = 'pill ' + (p === 'Indian' ? 'in' : 'fo'); s.textContent = p; td.append(s);
      });
    } else {
      const span = document.createElement('span'); span.textContent = fmt[c.fmt || 'text'](v);
      if (c.sign && v != null) span.className = v >= 0 ? 'up' : 'down';
      if (c.color) span.className = c.color;
      if (c.bar && v != null) {
        const bar = document.createElement('div'); bar.className = 'bar ' + (c.color || (v >= 0 ? 'upb' : 'downb'));
        bar.style.width = (Math.abs(v) / maxOf[c.key] * 100) + '%';
        td.classList.add('hasbar'); td.append(bar);
      }
      if (c.small) span.classList.add('muted');
      td.append(span);
    }
    tr.append(td);
  });
  b.append(tr);
});

function istFmt(ms) {
  return new Date(ms).toLocaleTimeString('en-GB', {hour: '2-digit', minute: '2-digit', hour12: false, timeZone: 'Asia/Kolkata'});
}
function istDay(ms) {
  const f = d => new Date(d).toLocaleDateString('en-CA', {timeZone: 'Asia/Kolkata'});
  return f(ms) === f(Date.now()) ? 'today'
    : new Date(ms).toLocaleDateString('en-IN', {weekday: 'short', day: 'numeric', month: 'short', timeZone: 'Asia/Kolkata'});
}
function spark(pts) {
  const ns = 'http://www.w3.org/2000/svg', w = 64, ht = 20;
  const s = document.createElementNS(ns, 'svg'); s.setAttribute('width', w); s.setAttribute('height', ht); s.classList.add('mini');
  const ys = pts.map(p => p[1]), lo = Math.min(...ys), hi = Math.max(...ys), t0 = pts[0][0], t1 = pts[pts.length - 1][0];
  const d = pts.map((p, i) => (i ? 'L' : 'M') + ((p[0] - t0) / Math.max(1, t1 - t0) * w).toFixed(1) + ',' + (ht - 2 - (p[1] - lo) / Math.max(1e-9, hi - lo) * (ht - 4)).toFixed(1)).join('');
  const path = document.createElementNS(ns, 'path'); path.setAttribute('d', d);
  path.setAttribute('class', ys[ys.length - 1] >= ys[0] ? 'lup' : 'ldown'); s.append(path); return s;
}
function draw(sym) {
  const pts = ptsOf(sym), card = document.getElementById('card'), sv = document.getElementById('sv');
  document.getElementById('cs').textContent = sym;
  sv.replaceChildren();
  if (pts.length < 2) {
    document.getElementById('cp').textContent = '';
    document.getElementById('cc').textContent = 'Price chart unavailable right now. Tap Refresh now to retry.';
    ['t0', 'hl', 't1'].forEach(i => document.getElementById(i).textContent = '');
    return;
  }
  const W = 280, H = 120, ns = 'http://www.w3.org/2000/svg';
  sv.setAttribute('viewBox', `0 0 ${W} ${H}`);
  const ys = pts.map(p => p[1]), lo = Math.min(...ys), hi = Math.max(...ys), pad = (hi - lo) * 0.08 || 1;
  const t0 = pts[0][0], t1 = pts[pts.length - 1][0];
  const X = t => (t - t0) / Math.max(1, t1 - t0) * W, Y = v => H - 4 - (v - lo + pad) / (hi - lo + 2 * pad) * (H - 8);
  const up = ys[ys.length - 1] >= ys[0], col = up ? P.up : P.down;
  const line = pts.map((p, i) => (i ? 'L' : 'M') + X(p[0]).toFixed(1) + ',' + Y(p[1]).toFixed(1)).join('');
  const defs = document.createElementNS(ns, 'defs');
  defs.innerHTML = `<linearGradient id="g" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${col}" stop-opacity=".35"/><stop offset="1" stop-color="${col}" stop-opacity="0"/></linearGradient>`;
  sv.append(defs);
  const area = document.createElementNS(ns, 'path');
  area.setAttribute('d', line + `L${X(t1).toFixed(1)},${H}L0,${H}Z`); area.setAttribute('fill', 'url(#g)'); sv.append(area);
  const base = document.createElementNS(ns, 'line');
  base.setAttribute('x1', 0); base.setAttribute('x2', W); base.setAttribute('y1', Y(ys[0])); base.setAttribute('y2', Y(ys[0]));
  base.setAttribute('class', 'base'); sv.append(base);
  const pl = document.createElementNS(ns, 'path'); pl.setAttribute('d', line); pl.setAttribute('stroke', col);
  pl.setAttribute('fill', 'none'); pl.setAttribute('stroke-width', 2); sv.append(pl);
  const dot = document.createElementNS(ns, 'circle'); dot.setAttribute('cx', X(t1)); dot.setAttribute('cy', Y(ys[ys.length - 1]));
  dot.setAttribute('r', 3.5); dot.setAttribute('fill', col); sv.append(dot);
  const last = ys[ys.length - 1], chg = (last / ys[0] - 1) * 100;
  document.getElementById('cp').textContent = fmt.price(last);
  const cc = document.getElementById('cc'); const day = istDay(t1);
  cc.textContent = (chg >= 0 ? '▲ ' : '▼ ') + fmt.pct(chg) + (day === 'today' ? ' today' : ' on ' + day + ' (last session)')
    + ' · ' + (D.charts[sym].src || '');
  cc.className = 'sub ' + (up ? 'up' : 'down');
  document.getElementById('t0').textContent = istFmt(t0);
  document.getElementById('t1').textContent = istFmt(t1);
  document.getElementById('hl').textContent = 'L ' + fmt.price(lo) + ' · H ' + fmt.price(hi);
}
const card = document.getElementById('card'), wrap = document.getElementById('wrap');
let pinned = null;
function show(tr) {
  draw(tr.dataset.sym); card.hidden = false;
  const cw = card.offsetWidth, ch = card.offsetHeight, H = window.innerHeight;
  let top = tr.offsetTop + tr.offsetHeight + 4;
  if (top + ch > H) top = tr.offsetTop - ch - 4;
  top = Math.max(0, Math.min(top, H - ch));
  const left = Math.max(0, wrap.clientWidth - cw - 8);
  card.style.top = top + 'px'; card.style.left = left + 'px';
  document.querySelectorAll('tr.on').forEach(x => x.classList.remove('on')); tr.classList.add('on');
}
function hide() { if (!pinned) { card.hidden = true; document.querySelectorAll('tr.on').forEach(x => x.classList.remove('on')); } }
b.querySelectorAll('tr').forEach(tr => {
  tr.addEventListener('pointerenter', e => { if (e.pointerType === 'mouse' && !pinned) show(tr); });
  tr.addEventListener('pointerleave', e => { if (e.pointerType === 'mouse') hide(); });
  tr.addEventListener('click', () => {
    if (pinned === tr) { pinned = null; hide(); return; }
    pinned = tr; show(tr);
  });
});
document.addEventListener('click', e => { if (!e.target.closest('tr')) { pinned = null; hide(); } });
</script>
<style>
*{box-sizing:border-box}
body{margin:0;font-family:"Source Sans Pro","Inter",system-ui,sans-serif;color:var(--fg);background:transparent;font-size:14px}
#wrap{position:relative;border:1px solid var(--line);border-radius:12px;overflow:hidden}
table{width:100%;border-collapse:collapse}
th{font-size:12px;font-weight:600;color:var(--muted);text-align:left;padding:9px 10px;background:var(--panel);border-bottom:1px solid var(--line)}
td{padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:middle;position:relative;white-space:nowrap}
tr:last-child td{border-bottom:0}
tbody tr{cursor:pointer;transition:background .12s}
tbody tr:hover,tbody tr.on{background:var(--hover)}
.r{text-align:right}
.sym{font-weight:700;margin-right:8px}
.mini{vertical-align:middle}
.mini path{fill:none;stroke-width:1.6}
.lup{stroke:var(--up)}.ldown{stroke:var(--down)}
.up{color:var(--up);font-weight:600}.down{color:var(--down);font-weight:600}
.muted{color:var(--muted);font-size:12px;white-space:normal}
td.hasbar span{position:relative}
.bar{position:absolute;top:6px;bottom:6px;right:6px;border-radius:4px;opacity:.18}
.upb{background:var(--up)}.downb{background:var(--down)}
.pill{display:inline-block;padding:1px 8px;border-radius:999px;font-size:11px;font-weight:700;margin-right:4px}
.pill.in{background:rgba(249,115,22,.16);color:#f97316}.pill.fo{background:rgba(96,165,250,.18);color:var(--accent)}
#card{position:absolute;z-index:5;width:300px;pointer-events:none;background:var(--bg);border:1px solid var(--line);border-radius:12px;
  box-shadow:0 10px 30px rgba(0,0,0,.25);padding:10px 10px 8px}
.ch{display:flex;justify-content:space-between;font-weight:700;font-size:15px}
.sub{font-size:12px;margin:2px 0 6px;color:var(--muted)}
#sv{width:100%;height:120px;display:block}
.base{stroke:var(--muted);stroke-dasharray:3 3;stroke-width:1;opacity:.6}
.ft{display:flex;justify-content:space-between;font-size:11px;color:var(--muted);margin-top:4px}
@media (max-width:380px){td,th{padding:7px 6px}.mini{display:none}}
</style>
"""


def hover_table(df: pd.DataFrame, cols: list, charts: dict, key: str = "symbol"):
    """Render a table where hovering (or tapping) a row pops up that stock's intraday chart."""
    if df is None or df.empty:
        return
    rows = json.loads(df.to_json(orient="records"))
    data = {"rows": rows, "cols": cols, "charts": charts, "key": key}
    html = (HOVER_TABLE_JS
            .replace("__DATA__", json.dumps(data).replace("<", "\\u003c"))
            .replace("__PAL__", json.dumps(PAL)))
    height = max(205, 40 + 41 * len(rows) + 6)
    if hasattr(st, "iframe"):
        st.iframe(html.strip(), height=height)
    else:
        components.html(html, height=height, scrolling=False)


# ------------------------------------------------------------------ board


def render_deals():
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
        m3.metric(f"Net · {len(deals)} deals today", fmt_cr(buy_v - sell_v))

        tb, ts = top_by_stock(deals, "BUY"), top_by_stock(deals, "SELL")
        charts = charts_for(tuple(list(tb.get("symbol", [])) + list(ts.get("symbol", []))))
        st.caption("Hover over a stock (or tap it on your phone) to see its price chart for the latest session.")
        b, s = st.columns(2)
        with b:
            st.markdown("#### 🟢 Top 5 bought")
            if tb.empty:
                st.caption("No institutional buying yet.")
            hover_table(tb, [
                {"key": "symbol", "label": "Stock"},
                {"key": "value_cr", "label": "Bought", "fmt": "cr", "align": "r", "bar": True, "color": "up"},
                {"key": "who", "label": "Type", "pill": True},
            ], charts)
            if not tb.empty:
                st.caption("Buyers: " + " · ".join(f"**{r.symbol}** {r.names}" for r in tb.itertuples()))
        with s:
            st.markdown("#### 🔴 Top 5 sold")
            if ts.empty:
                st.caption("No institutional selling yet.")
            hover_table(ts, [
                {"key": "symbol", "label": "Stock"},
                {"key": "value_cr", "label": "Sold", "fmt": "cr", "align": "r", "bar": True, "color": "down"},
                {"key": "who", "label": "Type", "pill": True},
            ], charts)
            if not ts.empty:
                st.caption("Sellers: " + " · ".join(f"**{r.symbol}** {r.names}" for r in ts.itertuples()))

        # Net flow by stock
        if not inst.empty:
            net = (inst.assign(signed=inst["value_cr"].where(inst["side"] == "BUY", -inst["value_cr"]))
                       .groupby("symbol")["signed"].sum())
            net = net.reindex(net.abs().sort_values(ascending=False).index).head(12).sort_values()
            fig = go.Figure(go.Bar(
                x=net.values, y=net.index, orientation="h",
                marker_color=[PAL["up"] if v >= 0 else PAL["down"] for v in net.values],
                text=[fmt_cr(v) for v in net.values], textposition="auto",
                hovertemplate="%{y}: %{text}<extra></extra>",
            ))
            fig.update_layout(title="Net institutional money by stock (buy minus sell)")
            show_fig(style_fig(fig, height=max(260, 34 * len(net) + 70)))

            split = (inst.groupby(["who", "side"])["value_cr"].sum().reset_index())
            split["who"] = split["who"].str.replace(" institution", "")
            split["side"] = split["side"].str.title()
            fig2 = px.bar(split, x="who", y="value_cr", color="side", barmode="group",
                          color_discrete_map={"Buy": PAL["up"], "Sell": PAL["down"]},
                          labels={"who": "", "value_cr": "₹ crore", "side": ""},
                          title="Who is buying and who is selling")
            fig2.update_traces(hovertemplate="%{x} %{fullData.name}: ₹%{y:,.0f} cr<extra></extra>")
            show_fig(style_fig(fig2, height=300))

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


def render_big_money():
    try:
        ma = fetch_most_active()
    except Exception as e:
        show_error("most active stocks", e)
        ma = pd.DataFrame()
    try:
        vs = fetch_volume_spurts()
    except Exception as e:
        show_error("volume spikes", e)
        vs = pd.DataFrame()

    top = ma.head(10).copy() if not ma.empty else ma
    if not top.empty:
        top["delivery_pct"] = [fetch_delivery(s) for s in top["symbol"]]
    charts = charts_for(tuple(list(top.get("symbol", [])) + list(vs.head(10).get("symbol", []))))

    if not ma.empty:
        tm = ma.head(25).copy()
        tm = tm[tm["value_cr"] > 0]
        if len(tm) >= 2:
            tm["chg"] = tm["chg_pct"].fillna(0)
            tm["ltp_s"] = tm["ltp"].map(lambda v: f"₹{v:,.2f}" if pd.notna(v) else "–")
            tm["chg_s"] = tm["chg_pct"].map(lambda v: f"{v:+.2f}%" if pd.notna(v) else "")
            fig = px.treemap(tm, path=["symbol"], values="value_cr", color="chg",
                             color_continuous_scale=[[0, PAL["down"]], [0.5, "#6b7280"], [1, PAL["up"]]],
                             range_color=[-3, 3], custom_data=["ltp_s", "chg_s", "value_cr"],
                             title="Where the money is trading (box size = traded value, colour = % change)")
            fig.update_traces(texttemplate="<b>%{label}</b><br>%{customdata[1]}",
                              hovertemplate="<b>%{label}</b><br>%{customdata[0]} %{customdata[1]}"
                                            "<br>Traded ₹%{customdata[2]:,.0f} cr<extra></extra>",
                              marker=dict(line=dict(width=2, color=PAL["bg"])))
            fig.update_coloraxes(showscale=False)
            show_fig(style_fig(fig, height=380))

        st.markdown("#### Highest traded value")
        st.caption("Hover over a stock (or tap it) for its price chart. High delivery % means "
                   "buyers took shares into demat rather than trading them the same day.")
        hover_table(top, [
            {"key": "symbol", "label": "Stock"},
            {"key": "ltp", "label": "Price", "fmt": "price", "align": "r"},
            {"key": "chg_pct", "label": "Change", "fmt": "pct", "align": "r", "sign": True},
            {"key": "value_cr", "label": "Traded", "fmt": "cr", "align": "r", "bar": True, "color": "up"},
            {"key": "delivery_pct", "label": "Delivery", "fmt": "dpct", "align": "r"},
        ], charts)
    elif ma.empty:
        st.info("No live trading data yet.")

    if vs.empty:
        st.info("No volume-spike data from NSE right now.")
    else:
        st.markdown("#### Unusual volume spikes")
        st.caption("Price up on a big volume spike suggests buying pressure; price down suggests selling.")
        v10 = vs.head(10)
        pv = v10.dropna(subset=["vol_x_avg"]).copy()
        if not pv.empty:
            import math
            pv["chg"] = pv["chg_pct"].fillna(0)
            sizes = [12 + 8 * math.log10(max(1.0, float(x))) for x in pv["vol_x_avg"]]
            fig = go.Figure(go.Scatter(
                x=pv["vol_x_avg"], y=pv["chg"], mode="markers+text", text=pv["symbol"],
                textposition="top center",
                marker=dict(size=sizes, color=[PAL["up"] if c >= 0 else PAL["down"] for c in pv["chg"]],
                            opacity=0.8, line=dict(width=1, color=PAL["bg"])),
                hovertemplate="<b>%{text}</b><br>%{x:,.1f}× normal volume<br>%{y:+.2f}%<extra></extra>"))
            fig.add_hline(y=0, line_dash="dot", line_color=PAL["muted"])
            fig.update_xaxes(type="log", title="Volume vs 1-week average (×, log scale)")
            fig.update_yaxes(title="Price change %")
            show_fig(style_fig(fig, height=340))
        hover_table(v10, [
            {"key": "symbol", "label": "Stock"},
            {"key": "ltp", "label": "Price", "fmt": "price", "align": "r"},
            {"key": "chg_pct", "label": "Change", "fmt": "pct", "align": "r", "sign": True},
            {"key": "vol_x_avg", "label": "Volume vs avg", "fmt": "x", "align": "r", "bar": True, "color": "up"},
        ], charts)


def render_fii():
    try:
        fd = fetch_fii_dii()
    except Exception as e:
        show_error("FII/DII data", e)
        return
    if fd.empty:
        st.info("NSE hasn't published FII/DII figures yet.")
        return
    day = fd["date"].iloc[0] if "date" in fd else ""
    st.markdown(f"#### Cash market, {day}")
    cat = fd["category"] if "category" in fd else pd.Series([""] * len(fd))
    fd["who"] = ["FII / FPI" if ("FII" in str(c).upper() or "FPI" in str(c).upper()) else "DII" for c in cat]
    cols = st.columns(len(fd))
    for col, (_, r) in zip(cols, fd.iterrows()):
        col.metric(r["who"], fmt_cr(r["netValue"]),
                   delta="Net buyers" if r["netValue"] >= 0 else "-Net sellers")
    if fd[["buyValue", "sellValue"]].notna().all().all():
        long = fd.melt(id_vars="who", value_vars=["buyValue", "sellValue"], var_name="kind", value_name="cr")
        long["kind"] = long["kind"].map({"buyValue": "Bought", "sellValue": "Sold"})
        fig = px.bar(long, x="who", y="cr", color="kind", barmode="group", text_auto=",.0f",
                     color_discrete_map={"Bought": PAL["up"], "Sold": PAL["down"]},
                     labels={"who": "", "cr": "₹ crore", "kind": ""}, title="Gross buying vs selling")
        fig.update_traces(hovertemplate="%{x} %{fullData.name}: ₹%{y:,.0f} cr<extra></extra>")
        show_fig(style_fig(fig, height=320))
    fig2 = go.Figure(go.Bar(
        x=fd["netValue"], y=fd["who"], orientation="h",
        marker_color=[PAL["up"] if v >= 0 else PAL["down"] for v in fd["netValue"]],
        text=[fmt_cr(v) for v in fd["netValue"]], textposition="auto",
        hovertemplate="%{y}: %{text}<extra></extra>"))
    fig2.add_vline(x=0, line_color=PAL["muted"])
    fig2.update_layout(title="Net flow")
    show_fig(style_fig(fig2, height=220))
    st.caption("NSE releases these provisional totals around 6–7 pm IST each trading day. "
               "Until then this shows the previous session.")


def safe(fn, name: str):
    """Run one tab; if it fails, show a short note instead of breaking the whole app."""
    try:
        fn()
    except Exception as e:
        st.error(f"Something went wrong drawing {name}. The other tabs still work. "
                 "Open “Data check” at the bottom of the page and send me what it shows.")
        with st.expander("Error details"):
            st.code(f"{type(e).__name__}: {e}"[:600])


@st.fragment(run_every=REFRESH_SECONDS)
def live_board():
    now = datetime.now(IST)
    status = market_status()
    dot = "🟢" if str(status).lower().startswith("open") else "⚪"
    c1, c2 = st.columns([3, 1])
    c1.markdown(f"{dot} **Market {status}** &nbsp;·&nbsp; updated {now:%d %b %Y, %H:%M:%S} IST")
    if c2.button("Refresh now", width="stretch"):
        st.cache_data.clear()

    tab1, tab2, tab3 = st.tabs(["🏦 Institutional deals", "💰 Big-money stocks", "🌍 FII / DII"])
    with tab1:
        safe(render_deals, "institutional deals")
    with tab2:
        safe(render_big_money, "big-money stocks")
    with tab3:
        safe(render_fii, "FII / DII")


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

with st.expander("Data check (for troubleshooting)"):
    st.caption("What NSE is sending right now. If a tab looks wrong, screenshot this and share it.")
    for label, path in (("Deals", "/api/snapshot-capital-market-largedeal"),
                        ("Most active", "/api/live-analysis-most-active-securities?index=value"),
                        ("Volume gainers", "/api/live-analysis-volume-gainers"),
                        ("FII/DII", "/api/fiidiiTradeReact")):
        st.markdown(f"**{label}**")
        st.json(raw_sample(path), expanded=False)

