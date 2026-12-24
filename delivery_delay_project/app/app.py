"""Step 8: Streamlit dashboard (dark, lime and purple) for the Delivery Delay model.

Run from the project folder:  streamlit run app/app.py
"""
import hmac
import json
import re
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pydeck as pdk
import requests
import streamlit as st

try:  # optional: browser GPS button (pip install streamlit-geolocation)
    from streamlit_geolocation import streamlit_geolocation
except Exception:
    streamlit_geolocation = None

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"
METRICS_PATH = ROOT / "reports" / "final_metrics.json"
PARAMS_PATH = ROOT / "reports" / "best_params.json"
OPTIONS_PATH = ROOT / "reports" / "feature_options.json"
TEST_PATH = ROOT / "data" / "processed" / "test.csv"
TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"
AGENTS_PATH = ROOT / "data" / "agents.csv"   # optional real roster: agent_id,age,rating,vehicle
FEATURES = ["distance_km", "agent_age", "agent_rating", "order_hour", "order_weekday",
            "weather", "traffic", "vehicle", "area", "category"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

st.set_page_config(page_title="Delivery Delay Predictor", page_icon="🚚", layout="wide", initial_sidebar_state="collapsed")

css = (APP_DIR / "style.css").read_text(encoding="utf-8")
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


# ---------- Splash intro (first load of a session only) ----------
SPLASH_CSS = """
<style>
.splash{position:fixed;inset:0;z-index:999999;background:#000;display:flex;flex-direction:column;
align-items:center;justify-content:center;font-family:'Poppins',sans-serif}
.splash-logo{font-size:clamp(3rem,11vw,7rem);font-weight:800;letter-spacing:.12em;color:#e50914;
text-shadow:0 0 30px rgba(229,9,20,.7),0 0 80px rgba(229,9,20,.4);animation:sl-in 1.6s cubic-bezier(.2,.8,.2,1) both}
.splash-logo span{color:#fff}
.splash-truck{font-size:3rem;margin-top:.4rem;animation:sl-drive 2.4s ease-in-out both}
.splash-bar{width:min(320px,60vw);height:4px;border-radius:99px;background:#222;margin-top:1.4rem;overflow:hidden}
.splash-bar::after{content:"";display:block;height:100%;width:0;background:linear-gradient(90deg,#e50914,#ff6a3d);
animation:sl-bar 2.6s ease-out forwards}
@keyframes sl-in{0%{opacity:0;transform:scale(1.8);filter:blur(14px)}60%{opacity:1;filter:blur(0)}100%{opacity:1;transform:scale(1)}}
@keyframes sl-drive{0%{transform:translateX(-160px);opacity:0}30%{opacity:1}100%{transform:translateX(160px);opacity:0}}
@keyframes sl-bar{to{width:100%}}
</style>
"""

splash = st.empty()  # always created, so the page layout is identical on every rerun
if "splash_done" not in st.session_state:
    st.session_state["splash_done"] = True
    splash.markdown(
        SPLASH_CSS
        + '<div class="splash"><div class="splash-logo">DELIVERY<span>AI</span></div>'
        '<div class="splash-truck">\U0001F69A\U0001F4A8</div><div class="splash-bar"></div></div>',
        unsafe_allow_html=True,
    )
    time.sleep(3)
    splash.empty()

# ---------- Login history (saved in a small SQLite file) ----------
DB_PATH = ROOT / "data" / "app_data.db"
IST = timezone(timedelta(hours=5, minutes=30))
_CREATE = ("CREATE TABLE IF NOT EXISTS login_events ("
           "id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT, role TEXT, logged_in_at TEXT)")


def log_login(username: str, role: str) -> None:
    """Record who signed in and when (IST). Never blocks the login if saving fails."""
    try:
        with closing(sqlite3.connect(DB_PATH)) as con:
            con.execute(_CREATE)
            con.execute("INSERT INTO login_events (username, role, logged_in_at) VALUES (?, ?, ?)",
                        (username, role, datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S")))
            con.commit()
    except Exception:
        pass


def read_logins(limit: int = 200) -> pd.DataFrame:
    try:
        with closing(sqlite3.connect(DB_PATH)) as con:
            con.execute(_CREATE)
            return pd.read_sql_query(
                "SELECT username, role, logged_in_at FROM login_events ORDER BY id DESC LIMIT ?",
                con, params=(limit,))
    except Exception:
        return pd.DataFrame(columns=["username", "role", "logged_in_at"])


# ---------- Login (Admin / Staff) ----------
DEMO_USERS = {
    "admin": {"password": "admin123", "role": "Admin"},
    "staff": {"password": "staff123", "role": "Staff"},
}


def get_users():
    """Real accounts come from Streamlit secrets; demo accounts are only a fallback."""
    try:
        users = {
            name.lower(): {"password": str(v["password"]), "role": str(v.get("role", "Staff"))}
            for name, v in st.secrets["users"].items()
        }
        if users:
            return users, False
    except Exception:
        pass
    return DEMO_USERS, True


def login_screen():
    users, is_demo = get_users()
    _, mid, _ = st.columns([1, 1.4, 1])
    with mid:
        html(
            '<div class="login-card"><span class="logo-dot big">🚚</span>'
            '<div class="login-title">DeliveryAI</div>'
            '<div class="login-sub">Sign in to continue</div></div>'
        )
        with st.form("login"):
            role = st.radio("Sign in as", ["Admin", "Staff"], horizontal=True)
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            ok = st.form_submit_button("Sign in")
        if is_demo:
            st.caption("Demo accounts: admin / admin123 · staff / staff123")
        if ok:
            u = users.get(username.strip().lower())
            if (u and u["role"].lower() == role.lower()
                    and hmac.compare_digest(u["password"].encode(), password.encode())):
                st.session_state["user"] = {"name": username.strip(), "role": u["role"]}
                log_login(username.strip().lower(), u["role"])
                st.rerun()
            else:
                st.error("Wrong username, password or role.")


if "user" not in st.session_state:
    login_screen()
    st.stop()

user = st.session_state["user"]
is_admin = user["role"] == "Admin"


def logout():
    st.session_state.pop("user", None)
    st.rerun()


# ---------- Model + data ----------
if not MODEL_PATH.exists():
    st.error("Model not found. Run `python src/run_all.py` first.")
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()
metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
model_name = "Logistic Regression"
if PARAMS_PATH.exists():
    model_name = json.loads(PARAMS_PATH.read_text()).get("model", model_name)

for _p in (OPTIONS_PATH, TEST_PATH):
    if not _p.exists():
        st.error(f"Missing {_p.name}. Run `python src/train_real.py` first, then upload data/processed and reports.")
        st.stop()

OPTIONS = json.loads(OPTIONS_PATH.read_text())
STATUS_COLORS = {"On time": (182, 240, 60), "At risk": (124, 58, 237), "Delayed": (239, 68, 68)}


@st.cache_data(show_spinner=False)
def load_orders(n: int = 60) -> pd.DataFrame:
    """Real deliveries from the held-out test set (never seen in training), scored live by the model."""
    df = pd.read_csv(TEST_PATH)
    df = df.sample(n=min(n, len(df)), random_state=7).reset_index(drop=True)
    prob = model.predict_proba(df[FEATURES])[:, 1]
    out = df.copy()
    out["prob"] = prob
    out["status"] = np.where(prob >= 0.5, "Delayed", np.where(prob >= 0.3, "At risk", "On time"))
    out["id"] = 10000 + np.arange(len(out))[::-1]
    out["lat"] = out["drop_lat"]
    out["lon"] = out["drop_lon"]
    out["color"] = out["status"].map(lambda s: list(STATUS_COLORS[s]) + [230])
    return out


@st.cache_data(show_spinner=False)
def typical_values() -> dict:
    """Most common / median value of every input, used to explain a prediction."""
    df = pd.read_csv(TEST_PATH)
    typ = {c: df[c].median() for c in ["distance_km", "agent_age", "agent_rating", "order_hour", "order_weekday"]}
    typ.update({c: df[c].mode().iloc[0] for c in ["weather", "traffic", "vehicle", "area", "category"]})
    return typ


orders = load_orders()
counts = orders["status"].value_counts()
n_total = len(orders)
share = {k: counts.get(k, 0) / n_total for k in ["On time", "At risk", "Delayed"]}

# ---------- Top bar ----------
@st.dialog("Staff login history", width="large")
def history_dialog():
    who = st.radio("Show", ["Staff", "Admin", "All"], horizontal=True, label_visibility="collapsed")
    df = read_logins()
    if who != "All":
        df = df[df["role"] == who]
    if df.empty:
        st.info("No logins recorded yet.")
        return
    rows = "".join(
        f'<tr><td data-label="User">{r.username}</td><td data-label="Role">{r.role}</td>'
        f'<td data-label="Logged in (IST)">{r.logged_in_at}</td></tr>'
        for r in df.itertuples()
    )
    html('<div class="table-wrap"><table class="orders"><thead><tr><th>User</th><th>Role</th>'
         f'<th>Logged in (IST)</th></tr></thead><tbody>{rows}</tbody></table></div>')


with st.container(key="topbar"):
    bar_left, bar_right = st.columns([5, 1])
    with bar_left:
        html('<div class="brand"><span class="logo-dot">🚚</span>DeliveryAI</div>')
    with bar_right:
        with st.popover(user["name"][:1].upper()):
            html(f'<div class="menu-head"><span class="avatar">{user["name"][:1].upper()}</span>'
                 f'<div><div class="menu-name">{user["name"]}</div>'
                 f'<span class="role-pill">{user["role"]}</span></div></div>')
            if is_admin and st.button("📋 Staff login history", key="open_hist"):
                st.session_state["show_hist"] = True
            if st.button("Log out", key="logout_btn"):
                logout()

if is_admin and st.session_state.pop("show_hist", False):
    history_dialog()

tab_names = ["Dashboard", "Predict"] + (["About"] if is_admin else [])
tabs = st.tabs(tab_names)
tab_dash, tab_predict = tabs[0], tabs[1]
tab_about = tabs[2] if is_admin else None

# =====================================================  DASHBOARD
with tab_dash:
    left, right = st.columns([1, 2.4], gap="medium")

    with left:
        on_time_rate = share["On time"] * 100
        html(
            '<div class="kpi-grid">'
            f'<div class="kpi light"><div class="kpi-name">Avg delivery distance</div><div class="kpi-val">{orders["distance_km"].mean():.1f} km</div></div>'
            f'<div class="kpi"><div class="kpi-name">Predicted on-time rate</div><div class="kpi-val">{on_time_rate:.0f}%</div></div>'
            f'<div class="kpi"><div class="kpi-name">Orders at risk</div><div class="kpi-val">{counts.get("At risk", 0) + counts.get("Delayed", 0)}</div></div>'
            f'<div class="kpi"><div class="kpi-name">Model accuracy</div><div class="kpi-val">{metrics.get("accuracy", 0):.1%}</div></div>'
            "</div>"
        )
        html(
            '<div class="card"><div class="card-title">Status Overview</div>'
            '<div class="stack">'
            f'<span style="width:{share["On time"]*100:.1f}%;background:#b6f03c"></span>'
            f'<span style="width:{share["At risk"]*100:.1f}%;background:#7c3aed"></span>'
            f'<span style="width:{share["Delayed"]*100:.1f}%;background:#ef4444"></span></div>'
            '<div class="legend">'
            f'<span><i style="background:#b6f03c"></i>On time {counts.get("On time", 0)}</span>'
            f'<span><i style="background:#7c3aed"></i>At risk {counts.get("At risk", 0)}</span>'
            f'<span><i style="background:#ef4444"></i>Delayed {counts.get("Delayed", 0)}</span></div></div>'
        )
        by_traffic = orders.groupby("traffic")["prob"].mean()
        by_traffic = by_traffic.reindex([t for t in ["Low", "Medium", "High", "Jam"] if t in by_traffic.index])
        bars = "".join(
            f'<div class="bar-row"><span>{k}</span><div class="bar-track"><div class="bar-fill" style="width:{v*100:.0f}%"></div></div><b>{v*100:.0f}%</b></div>'
            for k, v in by_traffic.items()
        )
        html(f'<div class="card"><div class="card-title">Delay risk by traffic</div>{bars}</div>')
        html(
            '<div class="premium"><div class="prem-top"><span class="logo-dot dark">🚚</span>'
            f'<span class="prem-pill">ROC-AUC {metrics.get("roc_auc", 0):.3f}</span></div>'
            f'<div class="prem-title">DeliveryAI Model</div>'
            f'<div class="prem-sub">{model_name}, trained on {len(pd.read_csv(TRAIN_PATH)):,} real deliveries</div></div>'
        )

    with right:
        html(f'<div class="map-pill">Deliveries shown: {n_total}</div>')
        layer = pdk.Layer(
            "ScatterplotLayer", data=orders[["lat", "lon", "color", "id", "status", "prob"]].assign(
                risk=lambda d: (d["prob"] * 100).round().astype(int)),
            get_position="[lon, lat]", get_fill_color="color", get_radius=1500,
            radius_min_pixels=6, radius_max_pixels=14, pickable=True,
        )
        st.pydeck_chart(
            pdk.Deck(
                layers=[layer],
                initial_view_state=pdk.ViewState(latitude=float(orders["lat"].mean()),
                                                 longitude=float(orders["lon"].mean()), zoom=4.3),
                map_style="dark",
                tooltip={"text": "#{id}  {status}\n{risk}% delay risk"},
            ),
            height=420,
        )
        html('<div class="card-title" style="margin-top:1rem">Orders</div>')
        flt = st.radio("Filter", ["All", "On time", "At risk", "Delayed"], horizontal=True, label_visibility="collapsed")
        view = orders if flt == "All" else orders[orders["status"] == flt]
        rows = "".join(
            f'<tr><td data-label="Order">#{r.id}</td><td data-label="Vehicle">{r.vehicle}</td>'
            f'<td data-label="Traffic">{r.traffic}</td><td data-label="Weather">{r.weather}</td>'
            f'<td data-label="Distance">{r.distance_km:.1f} km</td>'
            f'<td data-label="Delay risk">{r.prob*100:.0f}%</td>'
            f'<td data-label="Status"><span><span class="dot" style="background:rgb{STATUS_COLORS[r.status]}"></span>{r.status}</span></td></tr>'
            for r in view.head(6).itertuples()
        )
        html(
            '<div class="card"><div class="table-wrap"><table class="orders"><thead><tr><th>Order ID</th><th>Vehicle</th><th>Traffic</th>'
            f'<th>Weather</th><th>Distance</th><th>Delay risk</th><th>Status</th></tr></thead><tbody>{rows}</tbody></table></div></div>'
        )
        st.caption("These are real deliveries from the test data (never seen during training), scored live by the model.")

# =====================================================  PREDICT
def explain(row: dict, prob: float):
    """Chips from the model itself: how much each input moves the risk versus a typical delivery."""
    typ = typical_values()
    labels = {
        "traffic": f"Traffic: {row['traffic']}", "weather": f"Weather: {row['weather']}",
        "distance_km": f"Distance {row['distance_km']:g} km", "agent_rating": f"Agent rating {row['agent_rating']:.1f}",
        "vehicle": f"Vehicle: {row['vehicle']}", "area": f"Area: {row['area']}",
        "order_hour": f"Order hour {int(row['order_hour'])}:00", "agent_age": f"Agent age {int(row['agent_age'])}",
        "category": f"Category: {row['category']}",
    }
    chips = []
    for key, label in labels.items():
        alt = dict(row)
        alt[key] = typ[key]
        delta = prob - float(model.predict_proba(pd.DataFrame([alt])[FEATURES])[0, 1])
        if abs(delta) >= 0.02:
            chips.append((abs(delta), f"{label} ({delta * 100:+.0f}% risk)", "bad" if delta > 0 else "good"))
    chips.sort(reverse=True)
    return [(t, k) for _, t, k in chips[:6]] or [("Typical conditions", "good")]


# =====================================================  LIVE ROUTE / WEATHER / TRAFFIC HELPERS
HEADERS = {"User-Agent": "DeliveryAI-field-project/1.0 (student project)"}
METRO_RE = re.compile(r"\b(delhi|mumbai|bengaluru|bangalore|chennai|kolkata|hyderabad|pune|ahmedabad)\b")
WEATHER_SEVERITY = ["Sunny", "Cloudy", "Windy", "Fog", "Stormy"]


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    la1, lo1, la2, lo2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return float(6371.0 * 2 * np.arcsin(np.sqrt(a)))


def to_option(label: str, options: list, fallback: str) -> str:
    """Match a label to the dataset's own spelling (case-insensitive, first 5 letters)."""
    for o in options:
        if str(o).lower()[:5] == str(label).lower()[:5]:
            return o
    return fallback


def weather_label(code, wind) -> str:
    """Open-Meteo weather code -> the categories used in the training data."""
    code, wind = int(code or 0), float(wind or 0)
    if code in (95, 96, 99) or code in (65, 67, 75, 82, 86):
        return "Stormy"
    if code in (45, 48):
        return "Fog"
    if wind >= 35:
        return "Windy"
    if code in (0, 1):
        return "Sunny"
    return "Cloudy"


def traffic_from_ratio(ratio: float) -> str:
    """current speed / free-flow speed -> Low / Medium / High / Jam."""
    return "Low" if ratio >= 0.8 else "Medium" if ratio >= 0.6 else "High" if ratio >= 0.4 else "Jam"


def traffic_heuristic(hour: int, weekday: int) -> str:
    """Fallback when no live traffic key is set: typical Indian city rush hours."""
    if weekday < 5 and (8 <= hour < 11 or 17 <= hour < 21):
        return "High"
    if weekday < 5 and 11 <= hour < 17:
        return "Medium"
    if weekday >= 5 and 17 <= hour < 21:
        return "Medium"
    return "Low"


def classify_area(addr: dict, options: list) -> str:
    text = " ".join(str(v) for v in addr.values()).lower()
    if METRO_RE.search(text):
        label = "Metropolitian"
    elif addr.get("city") or addr.get("town") or addr.get("municipality"):
        label = "Urban"
    elif addr.get("village") or addr.get("hamlet") or addr.get("suburb") or addr.get("neighbourhood"):
        label = "Semi-Urban"
    else:
        label = "Other"
    return to_option(label, options, options[0])


@st.cache_data(ttl=3600, show_spinner=False)
def geocode(query: str):
    """Address search (OpenStreetMap Nominatim). None = service problem, [] = nothing found."""
    try:
        r = requests.get("https://nominatim.openstreetmap.org/search", headers=HEADERS, timeout=10,
                         params={"q": query, "format": "jsonv2", "limit": 5, "countrycodes": "in", "addressdetails": 1})
        return [{"name": h["display_name"], "lat": float(h["lat"]), "lon": float(h["lon"]), "addr": h.get("address", {})}
                for h in r.json()]
    except Exception:
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def reverse_geocode(lat: float, lon: float) -> dict:
    try:
        r = requests.get("https://nominatim.openstreetmap.org/reverse", headers=HEADERS, timeout=10,
                         params={"lat": lat, "lon": lon, "format": "jsonv2", "addressdetails": 1})
        return r.json().get("address", {})
    except Exception:
        return {}


@st.cache_data(ttl=600, show_spinner=False)
def get_route(lat1, lon1, lat2, lon2) -> dict:
    try:
        r = requests.get(f"https://router.project-osrm.org/route/v1/driving/{lon1},{lat1};{lon2},{lat2}",
                         params={"overview": "full", "geometries": "geojson"}, timeout=10).json()["routes"][0]
        return {"km": r["distance"] / 1000, "min": r["duration"] / 60,
                "coords": r["geometry"]["coordinates"], "source": "road route"}
    except Exception:
        km = haversine_km(lat1, lon1, lat2, lon2) * 1.3
        return {"km": km, "min": km / 25 * 60, "coords": [[lon1, lat1], [lon2, lat2]], "source": "straight-line estimate"}


@st.cache_data(ttl=600, show_spinner=False)
def get_weather(lat: float, lon: float):
    try:
        c = requests.get("https://api.open-meteo.com/v1/forecast", timeout=10, params={
            "latitude": lat, "longitude": lon, "current": "temperature_2m,weather_code,wind_speed_10m"}).json()["current"]
        return {"temp": c["temperature_2m"], "code": c["weather_code"], "wind": c["wind_speed_10m"]}
    except Exception:
        return None


@st.cache_data(ttl=300, show_spinner=False)
def tomtom_ratio(lat: float, lon: float, key: str):
    try:
        d = requests.get("https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json", timeout=10,
                         params={"point": f"{lat},{lon}", "key": key}).json()["flowSegmentData"]
        return d["currentSpeed"] / max(d["freeFlowSpeed"], 1)
    except Exception:
        return None


def tomtom_key():
    try:
        return str(st.secrets["TOMTOM_API_KEY"])
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_agents() -> pd.DataFrame:
    """Agent roster. Use data/agents.csv for real agents; otherwise a demo roster built from
    real age / rating / vehicle combinations in the training data."""
    if AGENTS_PATH.exists():
        return pd.read_csv(AGENTS_PATH)
    t = pd.read_csv(TRAIN_PATH)[["agent_age", "agent_rating", "vehicle"]].dropna().drop_duplicates()
    df = t.sample(n=min(40, len(t)), random_state=3).reset_index(drop=True)
    df.columns = ["age", "rating", "vehicle"]
    df.insert(0, "agent_id", [f"AGT-{1001 + i}" for i in range(len(df))])
    return df


def place_picker(label: str, key: str, allow_gps: bool = False):
    """Returns (lat, lon, name, address) or None."""
    if allow_gps and streamlit_geolocation is not None and st.checkbox("📡 Use my live GPS location", key=f"{key}_gps"):
        loc = streamlit_geolocation()
        if loc and loc.get("latitude") is not None:
            lat, lon = float(loc["latitude"]), float(loc["longitude"])
            return lat, lon, "My live location", reverse_geocode(lat, lon)
        st.caption("Tap the button above and allow location access.")
        return None
    q = st.text_input(label, key=f"{key}_q", placeholder="e.g. Connaught Place, New Delhi")
    if len(q.strip()) < 3:
        return None
    hits = geocode(q.strip())
    if hits is None:
        st.warning("Place search is unavailable right now. Try again in a moment.")
        return None
    if not hits:
        st.warning("No place found. Try a more specific name.")
        return None
    names = [h["name"] for h in hits]
    pick = st.selectbox("Select the exact place", names, key=f"{key}_pick_{abs(hash(q.strip()))}")
    h = hits[names.index(pick)]
    return h["lat"], h["lon"], h["name"], h["addr"]


def live_conditions(start, end, hour: int, weekday: int) -> dict:
    route = get_route(start[0], start[1], end[0], end[1])
    coords = route["coords"]
    pts = [(c[1], c[0]) for c in (coords[0], coords[len(coords) // 2], coords[-1])]   # (lat, lon)

    wx = [get_weather(la, lo) for la, lo in pts]
    labels = [weather_label(w["code"], w["wind"]) if w else None for w in wx]
    known = [l for l in labels if l]
    worst = max(known, key=WEATHER_SEVERITY.index) if known else None

    key = tomtom_key()
    ratios = [r for r in ([tomtom_ratio(la, lo, key) for la, lo in pts] if key else []) if r is not None]
    if ratios:
        traffic, tsource = traffic_from_ratio(sum(ratios) / len(ratios)), "live traffic (TomTom)"
    else:
        traffic, tsource = traffic_heuristic(hour, weekday), "estimated from time of day"

    addr = end[3] or reverse_geocode(end[0], end[1])
    return {
        "route": route, "straight_km": haversine_km(start[0], start[1], end[0], end[1]),
        "weather": to_option(worst, OPTIONS["weather"], OPTIONS["weather"][0]) if worst else None,
        "weather_points": list(zip(["Start", "Middle", "End"], labels, wx)),
        "traffic": to_option(traffic, OPTIONS["traffic"], OPTIONS["traffic"][0]), "traffic_source": tsource,
        "area": classify_area(addr, OPTIONS["area"]),
    }


with tab_predict:
    html('<div class="card-title">Route</div>')
    r1, r2 = st.columns(2)
    with r1:
        start = place_picker("📍 Starting point", "start", allow_gps=True)
    with r2:
        end = place_picker("🏁 Delivery point", "end")

    html('<div class="card-title" style="margin-top:1rem">Delivery</div>')
    a1, a2, a3 = st.columns(3)
    agents = load_agents()
    with a1:
        agent_id = st.selectbox("🪪 Delivery agent ID", agents["agent_id"].tolist())
        agent = agents[agents["agent_id"] == agent_id].iloc[0]
        html(f'<div class="agent-card"><b>{agent_id}</b><span>Age {int(agent["age"])} · ⭐ {float(agent["rating"]):.1f}</span></div>')
    with a2:
        category = st.selectbox("📦 Item category", OPTIONS["category"])
        v_opts = OPTIONS["vehicle"]
        v_idx = v_opts.index(agent["vehicle"]) if agent["vehicle"] in v_opts else 0
        vehicle = st.selectbox("🛵 Vehicle", v_opts, index=v_idx, key=f"veh_{agent_id}")
    with a3:
        depart_now = st.checkbox("🕒 Depart now (live time)", value=True)
        if depart_now:
            _now = datetime.now(IST)
            hour, weekday = _now.hour, _now.weekday()
            st.caption(f"{WEEKDAYS[weekday]}, {_now:%H:%M} IST")
        else:
            hour = st.slider("Order hour", 0, 23, 18)
            weekday = WEEKDAYS.index(st.selectbox("Day", WEEKDAYS))

    st.write("")
    predict_clicked = st.button("🚀 Predict delivery status", disabled=not (start and end), key="predict_btn")

    if not (start and end):
        html('<div class="card muted" style="margin-top:1rem">Enter a starting point and a delivery point to see the route, live traffic and weather.</div>')
    else:
        with st.spinner("Reading the route, live weather and traffic..."):
            cond = live_conditions(start, end, hour, weekday)
        route = cond["route"]
        wx_line = " · ".join(
            f'{name}: {lab} {w["temp"]:.0f}°C' for name, lab, w in cond["weather_points"] if w and lab
        ) or "Weather service unavailable"
        html('<div class="card-title" style="margin-top:1rem">Live conditions</div>')
        html(
            '<div class="live-grid">'
            f'<div class="kpi light"><div class="kpi-name">Distance</div><div class="kpi-val">{cond["straight_km"]:.1f} km</div>'
            f'<div class="kpi-sub">{route["km"]:.1f} km by road · about {route["min"]:.0f} min</div></div>'
            f'<div class="kpi"><div class="kpi-name">Traffic</div><div class="kpi-val">{cond["traffic"]}</div>'
            f'<div class="kpi-sub">{cond["traffic_source"]}</div></div>'
            f'<div class="kpi"><div class="kpi-name">Weather (worst on route)</div><div class="kpi-val">{cond["weather"] or "Unknown"}</div>'
            f'<div class="kpi-sub">{wx_line}</div></div>'
            f'<div class="kpi"><div class="kpi-name">Area type</div><div class="kpi-val">{cond["area"]}</div>'
            '<div class="kpi-sub">from the delivery location</div></div></div>'
        )
        if not tomtom_key():
            st.caption("Traffic is estimated from the time of day. Add a TomTom key (TOMTOM_API_KEY in secrets) for live traffic.")

        with st.expander("Adjust detected values (what-if)"):
            o1, o2, o3 = st.columns(3)
            t_opts, w_opts, ar_opts = OPTIONS["traffic"], OPTIONS["weather"], OPTIONS["area"]
            traffic = o1.selectbox("Traffic", t_opts, index=t_opts.index(cond["traffic"]), key=f"ov_t_{cond['traffic']}")
            weather = o2.selectbox("Weather", w_opts, index=w_opts.index(cond["weather"]) if cond["weather"] in w_opts else 0,
                                   key=f"ov_w_{cond['weather']}")
            area = o3.selectbox("Area type", ar_opts, index=ar_opts.index(cond["area"]), key=f"ov_a_{cond['area']}")

        line = [[float(c[0]), float(c[1])] for c in route["coords"]]
        pts = pd.DataFrame([
            {"lon": start[1], "lat": start[0], "color": [182, 240, 60, 255], "name": "Start"},
            {"lon": end[1], "lat": end[0], "color": [239, 68, 68, 255], "name": "Delivery"},
        ])
        zoom = float(np.clip(12 - np.log2(max(cond["straight_km"], 1)), 3.5, 13))
        st.pydeck_chart(
            pdk.Deck(
                layers=[
                    pdk.Layer("PathLayer", data=[{"path": line}], get_path="path", get_color=[124, 58, 237, 220],
                              width_min_pixels=4),
                    pdk.Layer("ScatterplotLayer", data=pts, get_position="[lon, lat]", get_fill_color="color",
                              get_radius=300, radius_min_pixels=9, pickable=True),
                ],
                initial_view_state=pdk.ViewState(latitude=(start[0] + end[0]) / 2, longitude=(start[1] + end[1]) / 2, zoom=zoom),
                map_style="dark", tooltip={"text": "{name}"},
            ),
            height=340,
        )

        if predict_clicked:
            with st.spinner("Analysing the delivery..."):
                time.sleep(0.6)
                row = {
                    "distance_km": round(cond["straight_km"], 2), "agent_age": int(agent["age"]),
                    "agent_rating": float(agent["rating"]), "order_hour": int(hour), "order_weekday": int(weekday),
                    "weather": weather, "traffic": traffic, "vehicle": vehicle, "area": area, "category": category,
                }
                prob = float(model.predict_proba(pd.DataFrame([row])[FEATURES])[0, 1])
            pct = round(prob * 100)
            delayed = prob >= 0.5
            chips = "".join(
                f'<span class="chip {kind}" style="animation-delay:{0.5 + i * 0.15:.2f}s">{text}</span>'
                for i, (text, kind) in enumerate(explain(row, prob))
            )
            html(
                f'<div class="result-card {"delayed" if delayed else "ontime"}">'
                f'<div class="result-icon">{"⚠️" if delayed else "✅"}</div>'
                f'<div class="result-body"><div class="result-label">{"Likely DELAYED" if delayed else "Likely ON TIME"}</div>'
                f'<div class="result-sub">Agent {agent_id} · {cond["straight_km"]:.1f} km · estimated probability of delay</div></div>'
                f'<div class="result-pct">{pct}%</div></div>'
                '<div class="gauge"><div class="gauge-track">'
                f'<div class="gauge-marker" style="--p:{pct}%"></div></div>'
                '<div class="gauge-scale"><span>On time</span><span>Uncertain</span><span>Delayed</span></div></div>'
                '<div class="card-title" style="margin-top:1.2rem">What affects this delivery (vs a typical delivery)</div>'
                f'<div class="chips">{chips}</div>'
            )

# =====================================================  ABOUT
if tab_about is not None:
    with tab_about:
        html(
            '<div class="card"><div class="card-title">About the model</div>'
            f'<p class="muted">{model_name}, tested on unseen data.</p>'
            '<div class="kpi-grid">'
            f'<div class="kpi"><div class="kpi-name">Accuracy</div><div class="kpi-val">{metrics.get("accuracy", 0):.1%}</div></div>'
            f'<div class="kpi"><div class="kpi-name">Precision</div><div class="kpi-val">{metrics.get("precision", 0):.1%}</div></div>'
            f'<div class="kpi"><div class="kpi-name">Recall</div><div class="kpi-val">{metrics.get("recall", 0):.1%}</div></div>'
            f'<div class="kpi"><div class="kpi-name">ROC-AUC</div><div class="kpi-val">{metrics.get("roc_auc", 0):.3f}</div></div>'
            "</div></div>"
        )

html('<div class="app-footer">Field Project · Transport &amp; Logistics · built with scikit-learn and Streamlit</div>')