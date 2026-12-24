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
OPTIONS_PATH = ROOT / "reports" / "feature_options.json"
TEST_PATH = ROOT / "data" / "processed" / "test.csv"
TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"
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


with tab_predict:
    html('<div class="card-title">Delivery details</div>')
    c1, c2, c3 = st.columns(3)
    with c1:
        distance = st.number_input("📏 Distance (km)", min_value=0.5, max_value=100.0, value=8.0, step=0.5)
        vehicle = st.selectbox("🛵 Vehicle", OPTIONS["vehicle"])
        area = st.selectbox("🏙️ Area type", OPTIONS["area"])
    with c2:
        traffic = st.selectbox("🚦 Traffic", OPTIONS["traffic"])
        weather = st.selectbox("🌦️ Weather", OPTIONS["weather"])
        category = st.selectbox("📦 Item category", OPTIONS["category"])
    with c3:
        rating = st.slider("⭐ Agent rating", 1.0, 5.0, 4.5, 0.1)
        age = st.number_input("🧑 Agent age", min_value=18, max_value=70, value=30, step=1)
        hour = st.slider("🕒 Order hour", 0, 23, 18)
        weekday = st.selectbox("📅 Day", WEEKDAYS)
    predict = st.button("🚀 Predict delivery status")

    if predict:
        with st.spinner("Analysing route, weather and traffic..."):
            time.sleep(0.8)
            row = {
                "distance_km": distance, "agent_age": age, "agent_rating": rating, "order_hour": hour,
                "order_weekday": WEEKDAYS.index(weekday), "weather": weather, "traffic": traffic,
                "vehicle": vehicle, "area": area, "category": category,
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
            '<div class="result-sub">Estimated probability of delay</div></div>'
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