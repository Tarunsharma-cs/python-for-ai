"""Step 8: Streamlit dashboard (dark, lime and purple) for the Delivery Delay model.

Run from the project folder:  streamlit run app/app.py
"""
import hmac
import json
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"
METRICS_PATH = ROOT / "reports" / "final_metrics.json"
PARAMS_PATH = ROOT / "reports" / "best_params.json"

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

PLACES = ["Connaught Place", "Saket", "Dwarka", "Karol Bagh", "Rohini", "Lajpat Nagar",
          "Noida Sec 18", "Gurugram Sec 29", "Vasant Kunj", "Janakpuri", "Okhla", "Pitampura"]
STATUS_COLORS = {"On time": (182, 240, 60), "At risk": (124, 58, 237), "Delayed": (239, 68, 68)}


@st.cache_data(show_spinner=False)
def simulate_orders(n: int = 60) -> pd.DataFrame:
    """Simulated live orders, scored by the real trained model."""
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "distance_km": rng.uniform(1, 40, n).round(1),
        "driver_rating": np.clip(rng.normal(4.2, 0.5, n), 1, 5).round(1),
        "vehicle_type": rng.choice(["Bike", "Scooter", "Car", "Van"], n),
        "traffic_level": rng.choice(["Low", "Medium", "High"], n, p=[0.3, 0.4, 0.3]),
        "weather_condition": rng.choice(["Clear", "Cloudy", "Rainy", "Foggy", "Stormy"], n, p=[0.4, 0.25, 0.2, 0.1, 0.05]),
        "delivery_priority": rng.choice(["Low", "Standard", "Express"], n, p=[0.25, 0.5, 0.25]),
    })
    prob = model.predict_proba(df)[:, 1]
    out = df.copy()
    out["prob"] = prob
    out["status"] = np.where(prob >= 0.5, "Delayed", np.where(prob >= 0.3, "At risk", "On time"))
    out["id"] = 29100 + np.arange(n)[::-1]
    out["pickup"] = rng.choice(PLACES, n)
    out["drop"] = rng.choice(PLACES, n)
    out["days_ago"] = rng.integers(0, 6, n)
    out["lat"] = 28.62 + rng.normal(0, 0.06, n)
    out["lon"] = 77.2 + rng.normal(0, 0.07, n)
    out["color"] = out["status"].map(lambda s: list(STATUS_COLORS[s]) + [230])
    return out


orders = simulate_orders()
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
        by_traffic = orders.groupby("traffic_level")["prob"].mean().reindex(["Low", "Medium", "High"]).fillna(0)
        bars = "".join(
            f'<div class="bar-row"><span>{k}</span><div class="bar-track"><div class="bar-fill" style="width:{v*100:.0f}%"></div></div><b>{v*100:.0f}%</b></div>'
            for k, v in by_traffic.items()
        )
        html(f'<div class="card"><div class="card-title">Delay risk by traffic</div>{bars}</div>')
        html(
            '<div class="premium"><div class="prem-top"><span class="logo-dot dark">🚚</span>'
            f'<span class="prem-pill">ROC-AUC {metrics.get("roc_auc", 0):.3f}</span></div>'
            f'<div class="prem-title">DeliveryAI Model</div>'
            f'<div class="prem-sub">{model_name}, trained on {len(pd.read_csv(ROOT / "data" / "processed" / "train.csv")) if (ROOT / "data" / "processed" / "train.csv").exists() else "historical"} deliveries</div></div>'
        )

    with right:
        html(f'<div class="map-pill">Active deliveries: {n_total}</div>')
        layer = pdk.Layer(
            "ScatterplotLayer", data=orders[["lat", "lon", "color", "id", "status", "prob"]].assign(
                risk=lambda d: (d["prob"] * 100).round().astype(int)),
            get_position="[lon, lat]", get_fill_color="color", get_radius=380,
            radius_min_pixels=7, radius_max_pixels=16, pickable=True,
        )
        st.pydeck_chart(
            pdk.Deck(
                layers=[layer],
                initial_view_state=pdk.ViewState(latitude=28.62, longitude=77.2, zoom=9.4),
                map_style="dark",
                tooltip={"text": "#{id}  {status}\n{risk}% delay risk"},
            ),
            height=420,
        )
        html('<div class="card-title" style="margin-top:1rem">Orders</div>')
        flt = st.radio("Filter", ["All", "On time", "At risk", "Delayed"], horizontal=True, label_visibility="collapsed")
        view = orders if flt == "All" else orders[orders["status"] == flt]
        today = datetime.now()
        rows = "".join(
            f'<tr><td data-label="Order">#{r.id}</td><td data-label="Pickup">{r.pickup}</td>'
            f'<td data-label="Delivery">{r.drop}</td>'
            f'<td data-label="Date">{(today - timedelta(days=int(r.days_ago))).strftime("%d %b, %Y")}</td>'
            f'<td data-label="Delay risk">{r.prob*100:.0f}%</td>'
            f'<td data-label="Status"><span><span class="dot" style="background:rgb{STATUS_COLORS[r.status]}"></span>{r.status}</span></td></tr>'
            for r in view.head(6).itertuples()
        )
        html(
            '<div class="card"><div class="table-wrap"><table class="orders"><thead><tr><th>Order ID</th><th>Pickup</th><th>Delivery</th>'
            f'<th>Date</th><th>Delay risk</th><th>Status</th></tr></thead><tbody>{rows}</tbody></table></div></div>'
        )
        st.caption("Orders are simulated and scored live by the trained model.")

# =====================================================  PREDICT
def risk_factors(distance, traffic, weather, rating, priority):
    chips = []
    chips.append(("Heavy traffic", "bad") if traffic == "High" else
                 ("Light traffic", "good") if traffic == "Low" else ("Moderate traffic", "good"))
    chips.append((f"{weather} weather", "bad") if weather in ("Rainy", "Foggy", "Stormy") else (f"{weather} weather", "good"))
    chips.append((f"Long trip ({distance:g} km)", "bad") if distance > 25 else (f"Short trip ({distance:g} km)", "good"))
    chips.append((f"Low driver rating ({rating:.1f})", "bad") if rating < 3.8 else (f"Good driver rating ({rating:.1f})", "good"))
    if priority == "Express":
        chips.append(("Express: tight time promise", "bad"))
    return chips


with tab_predict:
    html('<div class="card-title">Delivery details</div>')
    c1, c2, c3 = st.columns(3)
    with c1:
        distance = st.number_input("📏 Distance (km)", min_value=0.5, max_value=100.0, value=12.0, step=0.5)
        vehicle = st.selectbox("🛵 Vehicle type", ["Bike", "Scooter", "Car", "Van"])
    with c2:
        traffic = st.selectbox("🚦 Traffic level", ["Low", "Medium", "High"])
        weather = st.selectbox("🌦️ Weather condition", ["Clear", "Cloudy", "Rainy", "Foggy", "Stormy"])
    with c3:
        rating = st.slider("⭐ Driver rating", 1.0, 5.0, 4.3, 0.1)
        priority = st.selectbox("📦 Delivery priority", ["Low", "Standard", "Express"], index=1)
    predict = st.button("🚀 Predict delivery status")

    if predict:
        with st.spinner("Analysing route, weather and traffic..."):
            time.sleep(0.8)
            row = pd.DataFrame([{
                "distance_km": distance, "driver_rating": rating, "vehicle_type": vehicle,
                "traffic_level": traffic, "weather_condition": weather, "delivery_priority": priority,
            }])
            prob = float(model.predict_proba(row)[0, 1])
        pct = round(prob * 100)
        delayed = prob >= 0.5
        chips = "".join(
            f'<span class="chip {kind}" style="animation-delay:{0.5 + i * 0.15:.2f}s">{text}</span>'
            for i, (text, kind) in enumerate(risk_factors(distance, traffic, weather, rating, priority))
        )
        html(
            f'<div class="result-card {"delayed" if delayed else "ontime"}">'
            f'<div class="result-icon">{"⚠️" if delayed else "✅"}</div>'
            f'<div class="result-body"><div class="result-label">{"Likely DELAYED" if delayed else "Likely ON TIME"}</div>'
            '<div class="result-sub">Estimated probability of delay</div></div>'
            f'<div class="result-pct">{pct}%</div></div>'
            '<div class="gauge"><div class="gauge-track">'
            f'<div class="gauge-marker" style="--p:{pct}%"></div></div>'
            '<div class="gauge-scale"><span>On time</span><span>Uncertain</span><span>Delayed</span></div></div>'
            '<div class="card-title" style="margin-top:1.2rem">What affects this delivery</div>'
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