from datetime import datetime, timedelta
import hashlib
import hmac
import os
import secrets
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import streamlit as st

st.set_page_config(
    page_title="Vegetable Inventory Stock Management & Demand Prediction",
    layout="wide",
)

CSV_FILE = "vegetable_data.csv"
ACTIVITY_LOG_FILE = "activity_log.csv"
USERS_FILE = "users.csv"
CATALOG_FILE = "veg_catalog.csv"
BASE_WEEK_START_DATE = datetime(2026, 1, 5)
MAX_LOGIN_ATTEMPTS = 5
LOCKOUT_SECONDS = 60
ADMIN_REFERRAL_CODE = "VEG-ADMIN-2026"

VEGETABLE_CATALOG_20 = [
    {"Vegetable": "Carrots", "Category": "Root Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 60.0, "Shelf Life (Days)": 14, "Cost (PHP/kg)": 65.0, "Batch Age (Days)": 2},
    {"Vegetable": "Potato", "Category": "Root Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 150.0, "Shelf Life (Days)": 30, "Cost (PHP/kg)": 55.0, "Batch Age (Days)": 3},
    {"Vegetable": "Onion", "Category": "Bulb Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 110.0, "Shelf Life (Days)": 30, "Cost (PHP/kg)": 90.0, "Batch Age (Days)": 4},
    {"Vegetable": "Garlic", "Category": "Bulb Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 50.0, "Shelf Life (Days)": 30, "Cost (PHP/kg)": 120.0, "Batch Age (Days)": 4},
    {"Vegetable": "Radish", "Category": "Root Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 40.0, "Shelf Life (Days)": 10, "Cost (PHP/kg)": 45.0, "Batch Age (Days)": 2},
    {"Vegetable": "Ginger", "Category": "Rhizome Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 35.0, "Shelf Life (Days)": 21, "Cost (PHP/kg)": 85.0, "Batch Age (Days)": 2},
    {"Vegetable": "Cabbage", "Category": "Leafy Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 50.0, "Shelf Life (Days)": 10, "Cost (PHP/kg)": 50.0, "Batch Age (Days)": 2},
    {"Vegetable": "Pechay", "Category": "Leafy Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 70.0, "Shelf Life (Days)": 3, "Cost (PHP/kg)": 40.0, "Batch Age (Days)": 2},
    {"Vegetable": "Spinach", "Category": "Leafy Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 40.0, "Shelf Life (Days)": 3, "Cost (PHP/kg)": 60.0, "Batch Age (Days)": 2},
    {"Vegetable": "Lettuce", "Category": "Leafy Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 35.0, "Shelf Life (Days)": 4, "Cost (PHP/kg)": 95.0, "Batch Age (Days)": 3},
    {"Vegetable": "Malunggay", "Category": "Leafy Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 50.0, "Shelf Life (Days)": 3, "Cost (PHP/kg)": 35.0, "Batch Age (Days)": 2},
    {"Vegetable": "Kangkong", "Category": "Leafy Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 75.0, "Shelf Life (Days)": 3, "Cost (PHP/kg)": 30.0, "Batch Age (Days)": 3},
    {"Vegetable": "Eggplant", "Category": "Fruit Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 45.0, "Shelf Life (Days)": 7, "Cost (PHP/kg)": 55.0, "Batch Age (Days)": 3},
    {"Vegetable": "Tomato", "Category": "Fruit Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 100.0, "Shelf Life (Days)": 6, "Cost (PHP/kg)": 60.0, "Batch Age (Days)": 4},
    {"Vegetable": "Cucumber", "Category": "Fruit Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 60.0, "Shelf Life (Days)": 7, "Cost (PHP/kg)": 45.0, "Batch Age (Days)": 4},
    {"Vegetable": "Squash", "Category": "Gourd / Squash", "Unit": "kg", "Reorder Threshold (kg)": 95.0, "Shelf Life (Days)": 21, "Cost (PHP/kg)": 40.0, "Batch Age (Days)": 3},
    {"Vegetable": "Bitter Gourd", "Category": "Gourd / Squash", "Unit": "kg", "Reorder Threshold (kg)": 45.0, "Shelf Life (Days)": 6, "Cost (PHP/kg)": 75.0, "Batch Age (Days)": 3},
    {"Vegetable": "Okra", "Category": "Pod Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 40.0, "Shelf Life (Days)": 4, "Cost (PHP/kg)": 50.0, "Batch Age (Days)": 3},
    {"Vegetable": "Bell Pepper", "Category": "Fruit Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 50.0, "Shelf Life (Days)": 7, "Cost (PHP/kg)": 130.0, "Batch Age (Days)": 4},
    {"Vegetable": "String Beans", "Category": "Legume / Bean", "Unit": "kg", "Reorder Threshold (kg)": 65.0, "Shelf Life (Days)": 5, "Cost (PHP/kg)": 65.0, "Batch Age (Days)": 3},
    {"Vegetable": "Chayote", "Category": "Gourd / Squash", "Unit": "kg", "Reorder Threshold (kg)": 55.0, "Shelf Life (Days)": 14, "Cost (PHP/kg)": 38.0, "Batch Age (Days)": 2},
    {"Vegetable": "Sweet Potato", "Category": "Root Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 80.0, "Shelf Life (Days)": 21, "Cost (PHP/kg)": 48.0, "Batch Age (Days)": 3},
]

SEASON_WEATHER_OPTIONS = {
    "Normal / Dry Season (1.00x)": {"default": 1.00},
    "Rainy / Typhoon Season (+15% Demand, +25% Leafy/Fruit)": {
        "default": 1.15,
        "Leafy Vegetable": 1.25,
        "Fruit Vegetable": 1.20,
    },
    "Cool / Holiday Peak Season (+20% Demand)": {"default": 1.20},
    "Hot / Summer Harvest (-10% Demand)": {"default": 0.90},
}


def detect_season_by_month(month: int) -> str:
    """Auto-detect Philippine seasonal pattern based on calendar month."""
    if month in (12, 1, 2):
        return "Cool / Holiday Peak Season (+20% Demand)"
    if month in (3, 4, 5):
        return "Normal / Dry Season (1.00x)"
    return "Rainy / Typhoon Season (+15% Demand, +25% Leafy/Fruit)"


# --- SECURITY: PBKDF2-HMAC-SHA256 PASSWORD HASHING ---
def hash_password(plain_password: str, salt_hex: str | None = None) -> tuple[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", plain_password.encode("utf-8"), salt, 100_000)
    return salt.hex(), dk.hex()


def verify_password(plain_password: str, salt_hex: str, expected_hash_hex: str) -> bool:
    _, computed_hash = hash_password(plain_password, salt_hex)
    return hmac.compare_digest(computed_hash, expected_hash_hex)


def make_user_record(username: str, plain_password: str, full_name: str, role: str, status: str = "Active") -> dict:
    salt_hex, pwd_hash = hash_password(plain_password)
    return {
        "Username": username,
        "Salt": salt_hex,
        "PasswordHash": pwd_hash,
        "Full Name": full_name,
        "Role": role,
        "Status": status,
        "FailedAttempts": 0,
        "LockedUntil": 0.0,
    }


# --- PERSISTENT USERS STORAGE (users.csv) ---
def default_users() -> list[dict]:
    return [
        make_user_record("admin", "123", "System Administrator", "Admin", "Active"),
        make_user_record("staff", "123", "Inventory Staff", "Staff", "Active"),
    ]


def save_users_to_disk(users: list[dict]) -> None:
    try:
        cols = ["Username", "Salt", "PasswordHash", "Full Name", "Role", "Status", "FailedAttempts", "LockedUntil"]
        pd.DataFrame(users, columns=cols).to_csv(USERS_FILE, index=False)
    except PermissionError:
        pass


def load_users_from_disk() -> list[dict]:
    if os.path.exists(USERS_FILE):
        try:
            df_u = pd.read_csv(USERS_FILE)
            if not df_u.empty and {"Username", "Salt", "PasswordHash", "Full Name", "Role"}.issubset(df_u.columns):
                if "Status" not in df_u.columns:
                    df_u["Status"] = "Active"
                if "FailedAttempts" not in df_u.columns:
                    df_u["FailedAttempts"] = 0
                if "LockedUntil" not in df_u.columns:
                    df_u["LockedUntil"] = 0.0
                df_u["FailedAttempts"] = pd.to_numeric(df_u["FailedAttempts"], errors="coerce").fillna(0).astype(int)
                df_u["LockedUntil"] = pd.to_numeric(df_u["LockedUntil"], errors="coerce").fillna(0.0).astype(float)
                return df_u.to_dict(orient="records")
        except Exception:
            pass
    u_list = default_users()
    save_users_to_disk(u_list)
    return u_list


# --- PERSISTENT CATALOG STORAGE (veg_catalog.csv) ---
def normalize_catalog(items: list[dict]) -> list[dict]:
    out = []
    seen = set()
    for it in items:
        name = str(it.get("Vegetable", "")).strip()
        if not name or name.lower() in seen:
            continue
        seen.add(name.lower())
        out.append(
            {
                "Vegetable": name,
                "Category": str(it.get("Category", "General Vegetable")).strip() or "General Vegetable",
                "Unit": str(it.get("Unit", "kg")).strip() or "kg",
                "Reorder Threshold (kg)": float(it.get("Reorder Threshold (kg)", 50.0) or 50.0),
                "Shelf Life (Days)": max(1, int(float(it.get("Shelf Life (Days)", 7) or 7))),
                "Cost (PHP/kg)": max(1.0, float(it.get("Cost (PHP/kg)", 50.0) or 50.0)),
                "Batch Age (Days)": max(0, int(float(it.get("Batch Age (Days)", 1) or 1))),
            }
        )
    return out


def save_catalog_to_disk(catalog: list[dict]) -> None:
    clean_cat = normalize_catalog(catalog)
    try:
        cols = [
            "Vegetable",
            "Category",
            "Unit",
            "Reorder Threshold (kg)",
            "Shelf Life (Days)",
            "Cost (PHP/kg)",
            "Batch Age (Days)",
        ]
        pd.DataFrame(clean_cat, columns=cols).to_csv(CATALOG_FILE, index=False)
    except PermissionError:
        pass


def load_catalog_from_disk() -> list[dict]:
    if os.path.exists(CATALOG_FILE):
        try:
            df_c = pd.read_csv(CATALOG_FILE)
            if not df_c.empty and "Vegetable" in df_c.columns:
                return normalize_catalog(df_c.to_dict(orient="records"))
        except Exception:
            pass
    c_list = normalize_catalog(VEGETABLE_CATALOG_20)
    save_catalog_to_disk(c_list)
    return c_list


# --- PERSISTENT ACTIVITY LOG STORAGE (activity_log.csv) ---
def load_activity_logs_from_disk() -> list[dict]:
    if os.path.exists(ACTIVITY_LOG_FILE):
        try:
            df_log = pd.read_csv(ACTIVITY_LOG_FILE)
            if not df_log.empty:
                for col in ["Timestamp", "User", "Role", "Action", "Details"]:
                    if col not in df_log.columns:
                        df_log[col] = "-" if col == "Role" else ""
                return df_log[["Timestamp", "User", "Role", "Action", "Details"]].to_dict(orient="records")
        except Exception:
            pass
    return []


def save_activity_logs_to_disk(logs: list[dict]) -> None:
    try:
        pd.DataFrame(logs, columns=["Timestamp", "User", "Role", "Action", "Details"]).to_csv(
            ACTIVITY_LOG_FILE, index=False
        )
    except PermissionError:
        pass


# --- SESSION STATE ---
if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "Light"
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "current_user" not in st.session_state:
    st.session_state.current_user = None
if "users" not in st.session_state:
    st.session_state.users = load_users_from_disk()
if "veg_catalog" not in st.session_state:
    st.session_state.veg_catalog = load_catalog_from_disk()
if "auto_season_mode" not in st.session_state:
    st.session_state.auto_season_mode = True
if "season_weather" not in st.session_state:
    st.session_state.season_weather = detect_season_by_month(datetime.now().month)
if "audit_logs" not in st.session_state:
    st.session_state.audit_logs = load_activity_logs_from_disk()
if "storage_mode" not in st.session_state:
    st.session_state.storage_mode = "Active Session"
if "confirm_reset_hist" not in st.session_state:
    st.session_state.confirm_reset_hist = False
if "confirm_reset_analytics" not in st.session_state:
    st.session_state.confirm_reset_analytics = False


def log_activity(action: str, details: str, actor: str | None = None, role: str | None = None) -> None:
    curr = st.session_state.get("current_user")
    if actor is None:
        actor = curr["Username"] if curr else "guest"
    if role is None:
        role = curr["Role"] if curr else "Guest"
    st.session_state.audit_logs.insert(
        0,
        {
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "User": actor,
            "Role": role,
            "Action": action,
            "Details": details,
        },
    )
    st.session_state.audit_logs = st.session_state.audit_logs[:500]
    save_activity_logs_to_disk(st.session_state.audit_logs)


def get_deleted_accounts_df() -> pd.DataFrame:
    if not st.session_state.audit_logs:
        return pd.DataFrame(columns=["Timestamp", "Deleted By", "Role", "Details"])
    df_l = pd.DataFrame(st.session_state.audit_logs)
    del_df = df_l[df_l["Action"] == "Delete User"].copy()
    if del_df.empty:
        return pd.DataFrame(columns=["Timestamp", "Deleted By", "Role", "Details"])
    del_df = del_df.rename(columns={"User": "Deleted By"})
    return del_df[["Timestamp", "Deleted By", "Role", "Details"]].reset_index(drop=True)


def apply_theme_css(mode: str) -> str:
    if mode == "Dark":
        st.markdown(
            """
            <style>
                .stApp {
                    background-color: #05070c;
                    color: #f1f5f9;
                }
                .main .block-container {
                    padding-top: 1.3rem;
                    padding-bottom: 2.5rem;
                }
                .app-header {
                    background: linear-gradient(135deg, #0f291e 0%, #14532d 55%, #0f172a 100%);
                    color: #ffffff;
                    padding: 1.25rem 1.5rem;
                    border-radius: 14px;
                    border: 1px solid #1e293b;
                    margin-bottom: 1.2rem;
                    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.5);
                }
                .app-header h1 {
                    margin: 0 0 0.25rem 0;
                    font-size: 1.6rem;
                    font-weight: 700;
                    color: #ffffff;
                }
                .app-header p {
                    margin: 0;
                    font-size: 0.92rem;
                    color: #bbf7d0;
                }
                div[data-testid="stMetric"] {
                    background-color: #000000;
                    border: 1px solid #1e293b;
                    border-left: 4px solid #22c55e;
                    border-radius: 10px;
                    padding: 0.85rem 1rem;
                    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.55);
                }
                div[data-testid="stMetric"] label,
                div[data-testid="stMetric"] div[data-testid="stMetricDelta"] {
                    display: none;
                }
                div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
                    color: #ffffff;
                    font-size: 1.6rem;
                    font-weight: 700;
                }
                [data-testid="stSidebar"] {
                    background-color: #090d16;
                    border-right: 1px solid #1e293b;
                }
                div[data-testid="stSegmentedControl"] > div {
                    background-color: #0f172a;
                    border: 1px solid #334155;
                    border-radius: 8px;
                    padding: 2px;
                }
                div[data-testid="stSegmentedControl"] button {
                    font-size: 0.82rem !important;
                    padding: 0.2rem 0.65rem !important;
                    min-height: 1.8rem !important;
                    border-radius: 6px !important;
                }
            </style>
            """,
            unsafe_allow_html=True,
        )
        return "dark_background"

    st.markdown(
        """
        <style>
            .stApp {
                background-color: #ffffff;
                color: #0f172a;
            }
            .main .block-container {
                padding-top: 1.3rem;
                padding-bottom: 2.5rem;
            }
            .app-header {
                background: linear-gradient(135deg, #166534 0%, #15803d 60%, #16a34a 100%);
                color: #ffffff;
                padding: 1.25rem 1.5rem;
                border-radius: 14px;
                border: 1px solid #bbf7d0;
                margin-bottom: 1.2rem;
                box-shadow: 0 4px 14px rgba(21, 128, 61, 0.16);
            }
            .app-header h1 {
                margin: 0 0 0.25rem 0;
                font-size: 1.6rem;
                font-weight: 700;
                color: #ffffff;
            }
            .app-header p {
                margin: 0;
                font-size: 0.92rem;
                color: #f0fdf4;
            }
            div[data-testid="stMetric"] {
                background-color: #ffffff;
                border: 1px solid #cbd5e1;
                border-left: 4px solid #16a34a;
                border-radius: 10px;
                padding: 0.85rem 1rem;
                box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
            }
            div[data-testid="stMetric"] label,
            div[data-testid="stMetric"] div[data-testid="stMetricDelta"] {
                display: none;
            }
            div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
                color: #0f172a;
                font-size: 1.6rem;
                font-weight: 700;
            }
            [data-testid="stSidebar"] {
                background-color: #f8fafc;
                border-right: 1px solid #e2e8f0;
            }
            div[data-testid="stSegmentedControl"] > div {
                background-color: #f1f5f9;
                border: 1px solid #cbd5e1;
                border-radius: 8px;
                padding: 2px;
            }
            div[data-testid="stSegmentedControl"] button {
                font-size: 0.82rem !important;
                padding: 0.2rem 0.65rem !important;
                min-height: 1.8rem !important;
                border-radius: 6px !important;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )
    return "default"


def render_theme_switcher(key_prefix: str) -> None:
    options = ["☀️ Light", "🌙 Dark"]
    current_opt = "🌙 Dark" if st.session_state.theme_mode == "Dark" else "☀️ Light"
    if hasattr(st, "segmented_control"):
        selected = st.segmented_control(
            "Theme",
            options=options,
            default=current_opt,
            selection_mode="single",
            label_visibility="collapsed",
            key=f"seg_theme_{key_prefix}",
        )
        if selected and selected != current_opt:
            st.session_state.theme_mode = "Dark" if "Dark" in selected else "Light"
            st.rerun()
    else:
        choice = st.radio(
            "Theme",
            options=["Light", "Dark"],
            index=1 if st.session_state.theme_mode == "Dark" else 0,
            horizontal=True,
            label_visibility="collapsed",
            key=f"rad_theme_{key_prefix}",
        )
        if choice != st.session_state.theme_mode:
            st.session_state.theme_mode = choice
            st.rerun()


mpl_style = apply_theme_css(st.session_state.theme_mode)


def generate_hundred_thousand_rows_df(seed: int = 42, n_weeks: int = 5000) -> pd.DataFrame:
    """Generate benchmark/stress-test dataset (100,000 rows: 20 vegetables x 5,000 weeks)."""
    rng = np.random.default_rng(seed)
    base_vegs = [item["Vegetable"] for item in VEGETABLE_CATALOG_20[:20]]
    n_vegs = len(base_vegs)
    total_rows = n_vegs * n_weeks

    veg_col = np.repeat(base_vegs, n_weeks)
    week_col = np.tile(np.arange(1, n_weeks + 1, dtype=np.int32), n_vegs)

    base_stock = np.repeat(rng.integers(180, 700, size=n_vegs).astype(np.float64), n_weeks)
    base_sales = np.repeat(rng.integers(35, 180, size=n_vegs).astype(np.float64), n_weeks)

    stock_kg = np.round(
        np.clip(base_stock - (week_col % 104) * 1.4 + rng.normal(0, 65, size=total_rows), 10.0, 980.0),
        2,
    )
    prev_sales_kg = np.round(
        np.clip(base_sales + (week_col % 52) * 2.5 + rng.normal(0, 35, size=total_rows), 5.0, 900.0),
        2,
    )
    demand_kg = np.round(
        np.clip(
            0.65 * prev_sales_kg
            + 0.15 * (1000.0 - stock_kg) * 0.2
            + (week_col % 52) * 1.5
            + rng.normal(0, 20, size=total_rows),
            5.0,
            1000.0,
        ),
        2,
    )

    return pd.DataFrame(
        {
            "Vegetable": veg_col,
            "Week": week_col,
            "Sales_kg": demand_kg,
            "Stock_kg": stock_kg,
            "Prev_Sales_kg": prev_sales_kg,
        }
    )


def normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "Vegetable" not in out.columns:
        out["Vegetable"] = "Carrots"
    if "Week" not in out.columns:
        out["Week"] = 1
    if "Sales_kg" not in out.columns:
        out["Sales_kg"] = 0.0
    if "Stock_kg" not in out.columns:
        out["Stock_kg"] = 0.0
    if "Prev_Sales_kg" not in out.columns:
        out["Prev_Sales_kg"] = out["Sales_kg"]

    out["Vegetable"] = out["Vegetable"].astype(str).str.strip()
    out = out[out["Vegetable"] != ""].copy()
    out["Week"] = pd.to_numeric(out["Week"], errors="coerce").fillna(1).astype(int)
    out["Sales_kg"] = pd.to_numeric(out["Sales_kg"], errors="coerce").fillna(0.0)
    out["Stock_kg"] = pd.to_numeric(out["Stock_kg"], errors="coerce").fillna(0.0)
    out["Prev_Sales_kg"] = pd.to_numeric(out["Prev_Sales_kg"], errors="coerce").fillna(out["Sales_kg"])
    return out.reset_index(drop=True)


def week_to_date_str(week_num: int) -> str:
    safe_wk = max(1, int(week_num))
    dt = BASE_WEEK_START_DATE + timedelta(weeks=safe_wk - 1)
    return dt.strftime("%Y-%m-%d")


def attach_date(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "Week" not in df.columns:
        return df.copy()
    out = df.copy()
    dates = out["Week"].apply(week_to_date_str)
    if "Date" in out.columns:
        out["Date"] = dates
    else:
        insert_pos = 1 if "Vegetable" in out.columns else 0
        out.insert(insert_pos, "Date", dates)
    return out


def perform_default_reset() -> None:
    default_df = generate_hundred_thousand_rows_df(seed=42, n_weeks=5000)
    fresh_cat = normalize_catalog(VEGETABLE_CATALOG_20)
    st.session_state.veg_catalog = fresh_cat
    save_catalog_to_disk(fresh_cat)
    compute_base_predictions.clear()
    save_data(default_df)
    log_activity("Reset Default Dataset", f"Restored {len(default_df):,} benchmark rows and 22-item catalog")


def load_data() -> pd.DataFrame:
    if "veg_df" in st.session_state:
        return normalize_df(st.session_state.veg_df)

    if os.path.exists(CSV_FILE):
        df = normalize_df(pd.read_csv(CSV_FILE))
        st.session_state.veg_df = df
        st.session_state.storage_mode = f"Disk CSV ({CSV_FILE})"
        return df

    df = generate_hundred_thousand_rows_df(seed=42, n_weeks=5000)
    try:
        df.to_csv(CSV_FILE, index=False)
        st.session_state.storage_mode = f"Disk CSV ({CSV_FILE})"
    except PermissionError:
        st.session_state.storage_mode = "Active Session (Cloud/Memory)"
    st.session_state.veg_df = df
    return df


def save_data(df: pd.DataFrame) -> None:
    clean_df = normalize_df(df)
    st.session_state.veg_df = clean_df
    try:
        clean_df.to_csv(CSV_FILE, index=False)
        st.session_state.storage_mode = f"Disk CSV ({CSV_FILE})"
    except PermissionError:
        st.session_state.storage_mode = "Active Session (Cloud/Memory)"
        st.warning("Could not overwrite vegetable_data.csv (close Excel if open). Updated in active session.")


def get_category_map(df: pd.DataFrame) -> dict[str, str]:
    cat_map = {item["Vegetable"]: item["Category"] for item in st.session_state.veg_catalog}
    if "Vegetable" in df.columns:
        for veg_name in df["Vegetable"].dropna().unique():
            cat_map.setdefault(veg_name, "General Vegetable")
    return cat_map


def attach_category(df: pd.DataFrame, cat_map: dict[str, str]) -> pd.DataFrame:
    if df.empty or "Vegetable" not in df.columns:
        return df.copy()
    out = df.copy()
    if "Category" in out.columns:
        out["Category"] = out["Vegetable"].map(cat_map).fillna(out["Category"]).fillna("General Vegetable")
    else:
        insert_pos = 2 if "Date" in out.columns else 1
        out.insert(insert_pos, "Category", out["Vegetable"].map(cat_map).fillna("General Vegetable"))
    return out


def render_banner(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="app-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def filter_and_sort_summary(
    df: pd.DataFrame, status_filter: str = "All", sort_by: str = "Vegetable"
) -> pd.DataFrame:
    out = df.copy()
    if out.empty:
        return out
    if status_filter != "All":
        out = out[out["Status"] == status_filter]
    if sort_by == "Suggested Reorder Qty (kg)":
        out = out.sort_values(["Suggested Reorder Qty (kg)", "Vegetable"], ascending=[False, True])
    elif sort_by == "Estimated Reorder Cost (PHP)":
        out = out.sort_values(["Estimated Reorder Cost (PHP)", "Vegetable"], ascending=[False, True])
    elif sort_by == "Additional Stock Needed (kg)":
        out = out.sort_values(["Additional Stock Needed (kg)", "Vegetable"], ascending=[False, True])
    elif sort_by == "Available Stock (kg)":
        out = out.sort_values(["Available Stock (kg)", "Vegetable"], ascending=[True, True])
    else:
        out = out.sort_values("Vegetable", ascending=True)
    return out.reset_index(drop=True)


@st.cache_data(show_spinner=False)
def compute_base_predictions(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for veg in sorted(df["Vegetable"].dropna().unique()):
        vdf = df[df["Vegetable"] == veg].sort_values("Week")
        if vdf.empty:
            continue

        if len(vdf) >= 3:
            X = vdf[["Week", "Stock_kg", "Prev_Sales_kg"]]
            y = vdf["Sales_kg"]
            model = LinearRegression()
            model.fit(X, y)

            last_week = int(vdf["Week"].max())
            next_week = last_week + 1
            last_week_sales = float(vdf.loc[vdf["Week"] == last_week, "Sales_kg"].iloc[-1])
            avail_stock = float(vdf["Stock_kg"].iloc[-1])

            next_X = pd.DataFrame(
                [{"Week": next_week, "Stock_kg": avail_stock, "Prev_Sales_kg": last_week_sales}]
            )
            pred_next_week = max(0.0, float(model.predict(next_X)[0]))

            future_rows = []
            curr_stock = avail_stock
            curr_prev_sales = last_week_sales
            for step in range(4):
                wk_f = next_week + step
                future_rows.append({"Week": wk_f, "Stock_kg": curr_stock, "Prev_Sales_kg": curr_prev_sales})
                curr_stock = max(10.0, curr_stock - 5.0)
            pred_next_month = float(np.maximum(0.0, model.predict(pd.DataFrame(future_rows))).sum())
        else:
            X = vdf[["Week"]]
            y = vdf["Sales_kg"]
            model = LinearRegression()
            model.fit(X, y)

            last_week = int(vdf["Week"].max())
            next_week = last_week + 1
            last_week_sales = float(vdf.loc[vdf["Week"] == last_week, "Sales_kg"].iloc[-1])
            pred_next_week = max(0.0, float(model.predict(pd.DataFrame({"Week": [next_week]}))[0]))
            avail_stock = float(vdf["Stock_kg"].iloc[-1])

            future_weeks = pd.DataFrame({"Week": [next_week, next_week + 1, next_week + 2, next_week + 3]})
            pred_next_month = float(np.maximum(0.0, model.predict(future_weeks)).sum())

        last_4_weeks_sales = float(vdf.tail(4)["Sales_kg"].sum())
        rows.append(
            {
                "Vegetable": veg,
                "Last Week": last_week,
                "Last Week Sales (kg)": round(last_week_sales, 2),
                "Next Week": next_week,
                "Base Predicted Next Week (kg)": round(pred_next_week, 2),
                "Last 4 Weeks Sales (kg)": round(last_4_weeks_sales, 2),
                "Base Predicted Next Month (kg)": round(pred_next_month, 2),
                "Available Stock (kg)": round(avail_stock, 2),
            }
        )
    return pd.DataFrame(rows)


def enrich_predictions_with_context(
    base_df: pd.DataFrame,
    cat_map: dict[str, str],
    season_key: str,
) -> pd.DataFrame:
    """Apply seasonal/weather multiplier, shelf-life perishability, smart reorder, and PHP cost."""
    if base_df.empty:
        return base_df.copy()

    season_cfg = SEASON_WEATHER_OPTIONS.get(season_key, {"default": 1.0})
    shelf_map = {item["Vegetable"]: int(item.get("Shelf Life (Days)", 7)) for item in st.session_state.veg_catalog}
    thresh_map = {item["Vegetable"]: float(item.get("Reorder Threshold (kg)", 50.0)) for item in st.session_state.veg_catalog}
    cost_map = {item["Vegetable"]: float(item.get("Cost (PHP/kg)", 50.0)) for item in st.session_state.veg_catalog}
    age_map = {item["Vegetable"]: int(item.get("Batch Age (Days)", 1)) for item in st.session_state.veg_catalog}

    out = base_df.copy()
    pred_weeks = []
    pred_months = []
    vs_last_kgs = []
    vs_last_pcts = []
    vs_prev_mos = []
    shortages = []
    suggested_reorders = []
    reorder_costs = []
    spoilage_values = []
    statuses = []
    shelf_lives = []
    days_left_list = []
    spoilage_risks = []
    season_mults = []

    for _, r in out.iterrows():
        veg = r["Vegetable"]
        cat = cat_map.get(veg, "General Vegetable")
        mult = float(season_cfg.get(cat, season_cfg.get("default", 1.0)))

        pred_wk = round(float(r["Base Predicted Next Week (kg)"]) * mult, 2)
        pred_mo = round(float(r["Base Predicted Next Month (kg)"]) * mult, 2)
        last_sales = float(r["Last Week Sales (kg)"])
        last_4_sales = float(r["Last 4 Weeks Sales (kg)"])
        avail = float(r["Available Stock (kg)"])
        unit_cost = float(cost_map.get(veg, 50.0))

        diff_wk = round(pred_wk - last_sales, 2)
        pct_wk = round((diff_wk / last_sales * 100.0) if last_sales != 0 else 0.0, 1)
        diff_mo = round(pred_mo - last_4_sales, 2)

        shelf_days = int(shelf_map.get(veg, 7))
        age_days = int(age_map.get(veg, 1))
        days_rem = max(0, shelf_days - age_days)

        if avail <= 0:
            spoil_risk = "NO STOCK"
            at_risk_php = 0.0
        elif days_rem <= 1:
            spoil_risk = "HIGH SPOILAGE RISK"
            at_risk_php = round(avail * unit_cost, 2)
        elif days_rem <= 2:
            spoil_risk = "NEAR EXPIRY"
            at_risk_php = round(avail * unit_cost * 0.5, 2)
        else:
            spoil_risk = "FRESH"
            at_risk_php = 0.0

        shortage = round(max(0.0, pred_wk - avail), 2)
        thresh = float(thresh_map.get(veg, 50.0))

        daily_demand = pred_wk / 7.0
        if shelf_days <= 4:
            max_safe_batch = daily_demand * shelf_days
            target_stock = min(pred_wk, max_safe_batch)
            suggested_qty = round(max(0.0, target_stock - avail), 2)
        else:
            target_stock = max(pred_wk * 1.15, thresh)
            suggested_qty = round(max(0.0, target_stock - avail), 2)

        est_reorder_php = round(suggested_qty * unit_cost, 2)
        status = "RESTOCK NEEDED" if (shortage > 0 or avail <= thresh) else "SUFFICIENT STOCK"

        season_mults.append(f"{mult:.2f}x")
        pred_weeks.append(pred_wk)
        pred_months.append(pred_mo)
        vs_last_kgs.append(diff_wk)
        vs_last_pcts.append(pct_wk)
        vs_prev_mos.append(diff_mo)
        shortages.append(shortage)
        suggested_reorders.append(suggested_qty)
        reorder_costs.append(est_reorder_php)
        spoilage_values.append(at_risk_php)
        statuses.append(status)
        shelf_lives.append(shelf_days)
        days_left_list.append(days_rem)
        spoilage_risks.append(spoil_risk)

    out["Season Factor"] = season_mults
    out["Predicted Next Week (kg)"] = pred_weeks
    out["Vs Last Week (kg)"] = vs_last_kgs
    out["Vs Last Week (%)"] = vs_last_pcts
    out["Predicted Next Month (kg)"] = pred_months
    out["Vs Prev Month (kg)"] = vs_prev_mos
    out["Additional Stock Needed (kg)"] = shortages
    out["Suggested Reorder Qty (kg)"] = suggested_reorders
    out["Estimated Reorder Cost (PHP)"] = reorder_costs
    out["At-Risk Spoilage Value (PHP)"] = spoilage_values
    out["Shelf Life (Days)"] = shelf_lives
    out["Days Left"] = days_left_list
    out["Perishability Alert"] = spoilage_risks
    out["Status"] = statuses
    return out


# =========================================================
# 1. LOGIN & REGISTRATION PAGE (REFERRAL CODE GATE + LOCKOUT)
# =========================================================
if not st.session_state.logged_in:
    _, right_col = st.columns([8.5, 1.5])
    with right_col:
        render_theme_switcher("login")

    render_banner(
        "Vegetable Inventory Stock Management & Demand Prediction System",
        "Protected by PBKDF2-SHA256 password hashing, per-account login lockout, and Admin Referral Code control.",
    )

    tab_login, tab_reg = st.tabs(["Login", "Registration"])

    with tab_login:
        with st.form("login_form"):
            username = st.text_input("Username", placeholder="Enter username (e.g. admin or staff)")
            password = st.text_input("Password", type="password", placeholder="Enter password (e.g. 123)")
            submitted = st.form_submit_button("Login", type="primary")
            if submitted:
                clean_user = username.strip()
                now_ts = time.time()
                target_u = next((u for u in st.session_state.users if u["Username"] == clean_user), None)

                if target_u and float(target_u.get("LockedUntil", 0.0)) > now_ts:
                    rem_sec = int(float(target_u["LockedUntil"]) - now_ts) + 1
                    st.error(f"Account '{clean_user}' is locked due to failed attempts. Try again in **{rem_sec} seconds**.")
                elif (
                    target_u
                    and target_u.get("Status", "Active") == "Active"
                    and verify_password(password, target_u["Salt"], target_u["PasswordHash"])
                ):
                    target_u["FailedAttempts"] = 0
                    target_u["LockedUntil"] = 0.0
                    save_users_to_disk(st.session_state.users)
                    st.session_state.logged_in = True
                    st.session_state.current_user = target_u
                    log_activity(
                        "Login",
                        f"Signed in as {target_u['Full Name']} ({target_u['Role']}) [PBKDF2 Verified]",
                        actor=target_u["Username"],
                        role=target_u["Role"],
                    )
                    st.rerun()
                else:
                    if target_u:
                        attempts = int(target_u.get("FailedAttempts", 0)) + 1
                        target_u["FailedAttempts"] = attempts
                        if attempts >= MAX_LOGIN_ATTEMPTS:
                            target_u["LockedUntil"] = now_ts + LOCKOUT_SECONDS
                            save_users_to_disk(st.session_state.users)
                            log_activity(
                                "Account Locked",
                                f"Locked '{clean_user}' for {LOCKOUT_SECONDS}s after {MAX_LOGIN_ATTEMPTS} failed logins",
                                actor=clean_user,
                                role=target_u.get("Role", "Staff"),
                            )
                            st.error(f"Account '{clean_user}' locked for {LOCKOUT_SECONDS} seconds.")
                        else:
                            save_users_to_disk(st.session_state.users)
                            left_tries = MAX_LOGIN_ATTEMPTS - attempts
                            log_activity(
                                "Failed Login",
                                f"Failed attempt #{attempts} for '{clean_user}'",
                                actor=clean_user,
                                role=target_u.get("Role", "Staff"),
                            )
                            st.error(f"Invalid credentials ({left_tries} attempt(s) left before lockout).")
                    else:
                        log_activity(
                            "Failed Login",
                            f"Unknown username attempt: '{clean_user or 'blank'}'",
                            actor=clean_user or "unknown",
                            role="Guest",
                        )
                        st.error("Invalid username or password. Default accounts: admin / 123 or staff / 123.")

    with tab_reg:
        st.caption("Public registration creates a **Staff** account by default. Registering as **Admin** requires a valid Admin Referral Code.")
        with st.form("register_form"):
            new_fullname = st.text_input("Full Name")
            new_username = st.text_input("New Username")
            new_password = st.text_input("New Password (min 4 chars)", type="password")
            account_type = st.selectbox("Account Role", ["Staff", "Admin (Requires Referral Code)"])
            referral_code_input = st.text_input(
                "Admin Referral Code (Required only if registering as Admin)",
                type="password",
                placeholder="Leave blank for Staff account",
            )
            reg_submitted = st.form_submit_button("Register Account", type="primary")
            if reg_submitted:
                clean_new_user = new_username.strip()
                wants_admin = account_type.startswith("Admin")

                if not new_fullname.strip() or not clean_new_user or not new_password:
                    st.warning("Please complete all required fields.")
                elif len(new_password) < 4:
                    st.warning("Password must be at least 4 characters long.")
                elif any(u["Username"].lower() == clean_new_user.lower() for u in st.session_state.users):
                    st.error("That username is already taken.")
                elif wants_admin and not hmac.compare_digest(referral_code_input.strip(), ADMIN_REFERRAL_CODE):
                    log_activity(
                        "Blocked Admin Registration",
                        f"Invalid Admin referral code attempt for username '{clean_new_user}'",
                        actor=clean_new_user,
                        role="Guest",
                    )
                    st.error("Invalid Admin Referral Code. You cannot create an Admin account without a valid code from the Admin.")
                else:
                    assigned_role = "Admin" if wants_admin else "Staff"
                    st.session_state.users.append(
                        make_user_record(clean_new_user, new_password, new_fullname.strip(), assigned_role, "Active")
                    )
                    save_users_to_disk(st.session_state.users)
                    log_activity(
                        "Register Account",
                        f"Created persistent hashed account '{clean_new_user}' ({assigned_role})"
                        + (" via Admin Referral Code" if wants_admin else ""),
                        actor=clean_new_user,
                        role=assigned_role,
                    )
                    st.success(f"{assigned_role} account '{clean_new_user}' created and saved to users.csv! You can now log in.")
    st.stop()


# =========================================================
# SIDEBAR NAVIGATION (LOGGED IN)
# =========================================================
data = load_data()
cat_map = get_category_map(data)
base_summary_df = compute_base_predictions(data)
user = st.session_state.current_user
is_admin = user["Role"] == "Admin"

st.sidebar.markdown("### Navigation Menu")
st.sidebar.markdown(f"**Signed in as:** {user['Full Name']}  \n**Role:** `{user['Role']}`")
render_theme_switcher("sidebar")

st.sidebar.markdown("**Season / Weather Factor (Rule Multiplier)**")
auto_season_chk = st.sidebar.checkbox(
    "Auto-detect by Month (Manual override if unchecked)",
    value=st.session_state.auto_season_mode,
    key="sidebar_auto_season_chk",
)
if auto_season_chk != st.session_state.auto_season_mode:
    st.session_state.auto_season_mode = auto_season_chk
    if auto_season_chk:
        auto_detected = detect_season_by_month(datetime.now().month)
        st.session_state.season_weather = auto_detected
        log_activity(
            "Auto-Detect Season",
            f"Enabled monthly auto-detection (Month {datetime.now().month} -> '{auto_detected}')",
        )
    else:
        log_activity(
            "Manual Season Mode",
            f"Switched to manual season selection (current: '{st.session_state.season_weather}')",
        )
    st.rerun()

if st.session_state.auto_season_mode:
    detected_season = detect_season_by_month(datetime.now().month)
    st.session_state.season_weather = detected_season
    st.sidebar.caption(f"Auto-detected (Month {datetime.now().month}): **{detected_season}**")
else:
    season_keys = list(SEASON_WEATHER_OPTIONS.keys())
    curr_season_idx = season_keys.index(st.session_state.season_weather) if st.session_state.season_weather in season_keys else 0
    manual_season = st.sidebar.selectbox(
        "Manual Season / Weather",
        options=season_keys,
        index=curr_season_idx,
        label_visibility="collapsed",
        key="sidebar_season_select",
    )
    if manual_season != st.session_state.season_weather:
        st.session_state.season_weather = manual_season
        log_activity("Manual Season Override", f"Manually set season/weather to '{manual_season}'")
        st.rerun()

summary_df = enrich_predictions_with_context(base_summary_df, cat_map, st.session_state.season_weather)
st.sidebar.divider()

menu = st.sidebar.radio(
    "Select Module",
    [
        "1. Dashboard",
        "2. User Management",
        "3. Vegetable Management",
        "4. Inventory Management",
        "5. Historical Sales",
        "6. Weekly Predictions",
        "7. Monthly Predictions",
        "8. Stock Shortage",
        "9. Analytics & Reports",
        "10. Logout",
    ],
)


# =========================================================
# 10. LOGOUT
# =========================================================
if menu == "10. Logout":
    render_banner("Logout", "End your current session safely.")
    st.write("Are you sure you want to log out of the system?")
    if st.button("Confirm Logout", type="primary"):
        log_activity("Logout", "Ended active session", actor=user["Username"], role=user["Role"])
        st.session_state.logged_in = False
        st.session_state.current_user = None
        st.rerun()


# =========================================================
# 1. DASHBOARD
# =========================================================
elif menu == "1. Dashboard":
    season_mode_label = "Auto by Month" if st.session_state.auto_season_mode else "Manual Override"
    render_banner(
        "Dashboard Overview",
        f"Real-time stock alerts, perishability warnings, peso reorder cost, and demand predictions ({st.session_state.season_weather} • {season_mode_label}).",
    )
    total_vegs = int(summary_df["Vegetable"].nunique()) if not summary_df.empty else 0
    total_stock = float(summary_df["Available Stock (kg)"].sum()) if not summary_df.empty else 0.0
    total_pred_week = float(summary_df["Predicted Next Week (kg)"].sum()) if not summary_df.empty else 0.0
    total_reorder_php = float(summary_df["Estimated Reorder Cost (PHP)"].sum()) if not summary_df.empty else 0.0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Total Vegetables", f"{total_vegs} items")
        st.caption("Total Vegetables")
    with c2:
        st.metric("Total Available Stock", f"{total_stock:.2f} kg")
        st.caption("Total Available Stock")
    with c3:
        st.metric("Predicted Demand (Next Week)", f"{total_pred_week:.2f} kg")
        st.caption("Predicted Demand (Next Week)")
    with c4:
        st.metric("Est. Reorder Cost", f"₱{total_reorder_php:,.2f}")
        st.caption("Est. Reorder Cost (PHP)")

    alert_col1, alert_col2 = st.columns(2)

    with alert_col1:
        st.subheader("⚠️ Low Stock & Restock Notifications")
        if not summary_df.empty:
            dash_alert_df = attach_category(summary_df, cat_map).copy()
            low_stock_items = dash_alert_df[dash_alert_df["Status"] == "RESTOCK NEEDED"].sort_values(
                "Available Stock (kg)", ascending=True
            )
            if not low_stock_items.empty:
                st.toast(f"⚠️ {len(low_stock_items)} vegetable(s) need restocking!", icon="⚠️")
                for _, item in low_stock_items.iterrows():
                    st.error(
                        f"**LOW STOCK: {item['Vegetable']} ({item['Category']})** — "
                        f"Stock: **{item['Available Stock (kg)']:.2f} kg** | "
                        f"Predicted Demand: {item['Predicted Next Week (kg)']:.2f} kg | "
                        f"Smart Reorder: **{item['Suggested Reorder Qty (kg)']:.2f} kg** "
                        f"(**₱{item['Estimated Reorder Cost (PHP)']:,.2f}**)"
                    )
            else:
                st.success("✅ All vegetables currently have sufficient stock.")

    with alert_col2:
        st.subheader("⏳ Perishability / Shelf-Life Alerts")
        if not summary_df.empty:
            perish_df = attach_category(summary_df, cat_map).copy()
            at_risk = perish_df[
                (perish_df["Available Stock (kg)"] > 0)
                & (perish_df["Perishability Alert"].isin(["HIGH SPOILAGE RISK", "NEAR EXPIRY"]))
            ].sort_values("Days Left", ascending=True)

            if not at_risk.empty:
                for _, p_item in at_risk.iterrows():
                    if p_item["Perishability Alert"] == "HIGH SPOILAGE RISK":
                        st.error(
                            f"**{p_item['Perishability Alert']}: {p_item['Vegetable']} ({p_item['Category']})** — "
                            f"**{p_item['Days Left']}d** left of {p_item['Shelf Life (Days)']}d shelf life | "
                            f"At-Risk Value: **₱{p_item['At-Risk Spoilage Value (PHP)']:,.2f}**"
                        )
                    else:
                        st.warning(
                            f"**{p_item['Perishability Alert']}: {p_item['Vegetable']} ({p_item['Category']})** — "
                            f"**{p_item['Days Left']}d** left of {p_item['Shelf Life (Days)']}d shelf life | "
                            f"At-Risk Value: **₱{p_item['At-Risk Spoilage Value (PHP)']:,.2f}**"
                        )
            else:
                st.success("✅ No stored vegetables are near expiry.")

    st.subheader("Inventory, Shelf-Life, Peso Cost & Smart Reorder Summary")
    if not summary_df.empty:
        dash_df = attach_category(
            summary_df[
                [
                    "Vegetable",
                    "Available Stock (kg)",
                    "Shelf Life (Days)",
                    "Perishability Alert",
                    "Predicted Next Week (kg)",
                    "Suggested Reorder Qty (kg)",
                    "Estimated Reorder Cost (PHP)",
                    "At-Risk Spoilage Value (PHP)",
                    "Status",
                ]
            ],
            cat_map,
        )
        st.dataframe(dash_df, use_container_width=True)
    else:
        st.info("No forecast rows available.")

    deleted_accts_dash = get_deleted_accounts_df()
    if not deleted_accts_dash.empty:
        st.subheader("🗑️ Recent Deleted User Accounts")
        for _, del_r in deleted_accts_dash.head(5).iterrows():
            st.error(f"**{del_r['Timestamp']}** — {del_r['Details']}")

    st.subheader("Time-to-Time Activity & Audit Log (Staff & Admin)")
    if st.session_state.audit_logs:
        st.dataframe(pd.DataFrame(st.session_state.audit_logs).head(30), use_container_width=True)
    else:
        st.caption("No recorded actions yet.")


# =========================================================
# 2. USER MANAGEMENT (REFERRAL CODE + DELETED ACCOUNTS LOG)
# =========================================================
elif menu == "2. User Management":
    render_banner("User Management", "Persistent user accounts (users.csv), Admin Referral Code, deleted user notices, and activity log.")

    if is_admin:
        st.info(f"🔑 **Admin Registration Referral Code:** `{ADMIN_REFERRAL_CODE}` *(Share only with authorized Admins)*")

    users_display = pd.DataFrame(
        [
            {
                "Username": u["Username"],
                "Full Name": u["Full Name"],
                "Role": u["Role"],
                "Failed Attempts": int(u.get("FailedAttempts", 0)),
                "Password Security": f"PBKDF2-SHA256 ({u['PasswordHash'][:12]}...)",
                "Status": u["Status"],
            }
            for u in st.session_state.users
        ]
    )
    st.dataframe(users_display, use_container_width=True)

    if is_admin:
        u_col1, u_col2 = st.columns(2)
        with u_col1:
            st.subheader("Add New User")
            with st.form("add_user_form"):
                u_name = st.text_input("Username")
                f_name = st.text_input("Full Name")
                u_pass = st.text_input("Password (min 4 chars)", type="password")
                u_role = st.selectbox("Role", ["Staff", "Admin"])
                if st.form_submit_button("Add User", type="primary"):
                    if u_name.strip() and f_name.strip() and len(u_pass) >= 4:
                        if any(u["Username"].lower() == u_name.strip().lower() for u in st.session_state.users):
                            st.error("Username already exists.")
                        else:
                            st.session_state.users.append(
                                make_user_record(u_name.strip(), u_pass, f_name.strip(), u_role, "Active")
                            )
                            save_users_to_disk(st.session_state.users)
                            log_activity("Add User", f"Created persistent account '{u_name.strip()}' ({u_role})")
                            st.success(f"User '{f_name.strip()}' saved to users.csv.")
                            st.rerun()
                    else:
                        st.warning("Please complete all fields (password at least 4 characters).")

        with u_col2:
            st.subheader("Delete User Account (Admin Only)")
            deletable_users = [
                u["Username"]
                for u in st.session_state.users
                if u["Username"] != user["Username"] and u["Username"] != "admin"
            ]
            if deletable_users:
                with st.form("delete_user_form"):
                    target_user = st.selectbox("Select User to Delete", deletable_users)
                    confirm_u_del = st.checkbox(f"Confirm deleting user '{target_user}'")
                    if st.form_submit_button("Delete User", type="secondary"):
                        if not confirm_u_del:
                            st.warning("Please confirm before deleting.")
                        else:
                            deleted_obj = next((u for u in st.session_state.users if u["Username"] == target_user), None)
                            del_role = deleted_obj["Role"] if deleted_obj else "User"
                            st.session_state.users = [
                                u for u in st.session_state.users if u["Username"] != target_user
                            ]
                            save_users_to_disk(st.session_state.users)
                            log_activity(
                                "Delete User",
                                f"Account '{target_user}' ({del_role}) was DELETED by Admin '{user['Username']}'",
                            )
                            st.error(f"🗑️ Account '{target_user}' ({del_role}) has been deleted and recorded in the Activity Log.")
                            st.rerun()
            else:
                st.info("No removable user accounts available.")
    else:
        st.warning("🔒 Restricted: Logged in as **Staff**. Only **Admin** accounts can add or delete users.")

    st.subheader("🗑️ Deleted User Accounts Record (Visible to Admin & Staff)")
    deleted_accts_df = get_deleted_accounts_df()
    if not deleted_accts_df.empty:
        st.error(f"⚠️ {len(deleted_accts_df)} user account(s) have been deleted in recorded system history.")
        st.dataframe(deleted_accts_df, use_container_width=True)
    else:
        st.info("No deleted user accounts recorded yet.")

    st.subheader("Time-to-Time Activity Log (Persistent Audit Trail)")
    if st.session_state.audit_logs:
        log_df = pd.DataFrame(st.session_state.audit_logs)
        log_filter_col1, log_filter_col2 = st.columns(2)
        with log_filter_col1:
            role_filter = st.selectbox("Filter by Role", ["All Roles", "Admin", "Staff", "Guest"], key="log_role_filter")
        with log_filter_col2:
            search_log_txt = st.text_input("Search Activity / User / Details", placeholder="e.g. Delete User, Stock Edit, admin...", key="log_search_txt")

        if role_filter != "All Roles":
            log_df = log_df[log_df["Role"] == role_filter]
        if search_log_txt.strip():
            q_l = search_log_txt.strip().lower()
            mask_l = (
                log_df["User"].astype(str).str.lower().str.contains(q_l, na=False)
                | log_df["Action"].astype(str).str.lower().str.contains(q_l, na=False)
                | log_df["Details"].astype(str).str.lower().str.contains(q_l, na=False)
            )
            log_df = log_df[mask_l]

        st.dataframe(log_df, use_container_width=True)
        st.caption(f"Saved continuously to `{ACTIVITY_LOG_FILE}` ({len(st.session_state.audit_logs)} total entries).")
    else:
        st.caption("No activity logs recorded yet.")


# =========================================================
# 3. VEGETABLE MANAGEMENT (PERSISTENT VEG_CATALOG.CSV)
# =========================================================
elif menu == "3. Vegetable Management":
    render_banner("Vegetable Management", "Persistent catalog (veg_catalog.csv) with shelf life, unit cost (₱), and Admin-only delete.")

    existing_cat_names = {item["Vegetable"] for item in st.session_state.veg_catalog}
    catalog_changed = False
    for v in sorted(data["Vegetable"].dropna().unique()):
        if v not in existing_cat_names:
            st.session_state.veg_catalog.append(
                {
                    "Vegetable": v,
                    "Category": "General Vegetable",
                    "Unit": "kg",
                    "Reorder Threshold (kg)": 50.0,
                    "Shelf Life (Days)": 7,
                    "Cost (PHP/kg)": 50.0,
                    "Batch Age (Days)": 1,
                }
            )
            catalog_changed = True
    if catalog_changed:
        st.session_state.veg_catalog = normalize_catalog(st.session_state.veg_catalog)
        save_catalog_to_disk(st.session_state.veg_catalog)

    st.dataframe(pd.DataFrame(st.session_state.veg_catalog), use_container_width=True)

    st.subheader("Add New Vegetable")
    with st.form("add_veg_form"):
        v_name = st.text_input("Vegetable Name (e.g. Tomato)")
        v_cat = st.selectbox(
            "Category",
            [
                "Root Vegetable",
                "Bulb Vegetable",
                "Rhizome Vegetable",
                "Leafy Vegetable",
                "Fruit Vegetable",
                "Gourd / Squash",
                "Pod Vegetable",
                "Legume / Bean",
                "Other",
            ],
        )
        v_cost = st.number_input("Unit Cost (PHP / kg)", min_value=1.0, max_value=2000.0, value=50.0)
        v_shelf = st.number_input("Shelf Life (Days)", min_value=1, max_value=90, value=5)
        v_thresh = st.number_input("Reorder Threshold (kg)", min_value=1.0, max_value=1000.0, value=50.0)
        init_sales = st.number_input("Initial Week 1 Sales (kg)", min_value=0.0, max_value=1000.0, value=25.0)
        init_stock = st.number_input("Initial Week 1 Stock (kg)", min_value=0.0, max_value=1000.0, value=60.0)
        if st.form_submit_button("Save Vegetable", type="primary"):
            if v_name.strip():
                clean_name = v_name.strip()
                if not any(x["Vegetable"].lower() == clean_name.lower() for x in st.session_state.veg_catalog):
                    st.session_state.veg_catalog.append(
                        {
                            "Vegetable": clean_name,
                            "Category": v_cat,
                            "Unit": "kg",
                            "Reorder Threshold (kg)": float(v_thresh),
                            "Shelf Life (Days)": int(v_shelf),
                            "Cost (PHP/kg)": float(v_cost),
                            "Batch Age (Days)": 1,
                        }
                    )
                    st.session_state.veg_catalog = normalize_catalog(st.session_state.veg_catalog)
                    save_catalog_to_disk(st.session_state.veg_catalog)
                if clean_name not in data["Vegetable"].values:
                    new_row = pd.DataFrame(
                        [
                            {
                                "Vegetable": clean_name,
                                "Week": 1,
                                "Sales_kg": init_sales,
                                "Stock_kg": init_stock,
                                "Prev_Sales_kg": init_sales,
                            }
                        ]
                    )
                    data = pd.concat([data, new_row], ignore_index=True)
                    compute_base_predictions.clear()
                    save_data(data)
                log_activity(
                    "Add Vegetable",
                    f"Added '{clean_name}' ({v_cat}, ₱{v_cost:.2f}/kg, shelf life {v_shelf}d, threshold {v_thresh:.1f} kg)",
                )
                st.success(f"Vegetable '{clean_name}' saved to veg_catalog.csv.")
                st.rerun()
            else:
                st.warning("Please enter a vegetable name.")

    st.subheader("Delete Vegetable (Admin Only)")
    if is_admin:
        all_veg_names = sorted(
            set(data["Vegetable"].dropna().unique()).union(
                {item["Vegetable"] for item in st.session_state.veg_catalog}
            )
        )
        if all_veg_names:
            with st.form("delete_veg_form"):
                del_veg_name = st.selectbox(
                    "Select Vegetable to Delete",
                    all_veg_names,
                    format_func=lambda v: f"{v} ({cat_map.get(v, 'General Vegetable')})",
                    key="del_veg_catalog_select",
                )
                confirm_del_veg = st.checkbox(f"I confirm deleting '{del_veg_name}' and all its historical records.")
                if st.form_submit_button("Delete Vegetable", type="secondary"):
                    if not confirm_del_veg:
                        st.warning("Please check the confirmation box before deleting.")
                    else:
                        data = data[data["Vegetable"] != del_veg_name].reset_index(drop=True)
                        st.session_state.veg_catalog = [
                            item for item in st.session_state.veg_catalog if item["Vegetable"] != del_veg_name
                        ]
                        save_catalog_to_disk(st.session_state.veg_catalog)
                        compute_base_predictions.clear()
                        save_data(data)
                        log_activity("Delete Vegetable", f"Admin deleted '{del_veg_name}' from catalog and records")
                        st.success(f"Deleted '{del_veg_name}' from catalog and inventory records.")
                        st.rerun()
    else:
        st.warning("🔒 Stricter Role Rule: **Staff** cannot delete vegetables. Please sign in as **Admin** to delete records.")


# =========================================================
# 4. INVENTORY MANAGEMENT (DUPLICATE WEEK GUARD + AUTO STOCK OPTION)
# =========================================================
elif menu == "4. Inventory Management":
    render_banner(
        "Inventory Management",
        "Filter stock, edit stock & batch age, add weekly records (with duplicate week & auto-deduct check), or delete (Admin only).",
    )

    f_col1, f_col2, f_col3 = st.columns(3)
    with f_col1:
        inv_status_filter = st.selectbox(
            "Filter by Stock Status",
            ["All", "RESTOCK NEEDED", "SUFFICIENT STOCK"],
            key="inv_status_filter",
        )
    with f_col2:
        inv_cat_filter = st.selectbox(
            "Filter by Category",
            ["All Categories"] + sorted(set(cat_map.values())),
            key="inv_cat_filter",
        )
    with f_col3:
        inv_sort_by = st.selectbox(
            "Sort Table By",
            ["Vegetable", "Suggested Reorder Qty (kg)", "Estimated Reorder Cost (PHP)", "Available Stock (kg)"],
            key="inv_sort_by",
        )

    filtered_inv_df = filter_and_sort_summary(summary_df, status_filter=inv_status_filter, sort_by=inv_sort_by)
    if not filtered_inv_df.empty:
        inv_disp = attach_category(
            filtered_inv_df[
                [
                    "Vegetable",
                    "Available Stock (kg)",
                    "Shelf Life (Days)",
                    "Days Left",
                    "Perishability Alert",
                    "Predicted Next Week (kg)",
                    "Suggested Reorder Qty (kg)",
                    "Estimated Reorder Cost (PHP)",
                    "Status",
                ]
            ],
            cat_map,
        )
        if inv_cat_filter != "All Categories":
            inv_disp = inv_disp[inv_disp["Category"] == inv_cat_filter]
        st.dataframe(inv_disp, use_container_width=True)
    else:
        st.info("No vegetables match the selected filter.")

    veg_list = sorted(data["Vegetable"].dropna().unique())
    if veg_list:
        col_edit, col_del = st.columns(2)

        with col_edit:
            st.subheader("Direct Stock & Batch Age Edit")
            default_edit_idx = veg_list.index("Bell Pepper") if "Bell Pepper" in veg_list else 0
            edit_veg = st.selectbox(
                "Select Vegetable to Edit Stock",
                veg_list,
                index=default_edit_idx,
                format_func=lambda v: f"{v} ({cat_map.get(v, 'General Vegetable')})",
                key="direct_edit_veg",
            )
            curr_veg_rows = data[data["Vegetable"] == edit_veg].sort_values("Week")
            latest_stock_val = float(curr_veg_rows["Stock_kg"].iloc[-1]) if not curr_veg_rows.empty else 0.0
            cat_entry = next((x for x in st.session_state.veg_catalog if x["Vegetable"] == edit_veg), None)
            curr_age_val = int(cat_entry.get("Batch Age (Days)", 1)) if cat_entry else 1

            with st.form("direct_stock_edit_form"):
                new_stock_kg = st.number_input(
                    "New Available Stock (kg)",
                    min_value=0.0,
                    max_value=10000.0,
                    value=latest_stock_val,
                    step=1.0,
                    key="direct_stock_input",
                )
                new_age_days = st.number_input(
                    "Current Batch Age (Days in Storage)",
                    min_value=0,
                    max_value=60,
                    value=curr_age_val,
                    step=1,
                    key="direct_age_input",
                )
                apply_all_rows = st.checkbox("Apply stock to all rows of this vegetable (instead of latest week only)")
                if st.form_submit_button("Update Stock Now", type="primary"):
                    mask = data["Vegetable"] == edit_veg
                    if apply_all_rows:
                        data.loc[mask, "Stock_kg"] = float(new_stock_kg)
                        scope_txt = "all rows"
                    else:
                        latest_idx = data[mask].sort_values("Week").index[-1]
                        data.loc[latest_idx, "Stock_kg"] = float(new_stock_kg)
                        scope_txt = "latest week"
                    for item in st.session_state.veg_catalog:
                        if item["Vegetable"] == edit_veg:
                            item["Batch Age (Days)"] = int(new_age_days)
                    save_catalog_to_disk(st.session_state.veg_catalog)
                    compute_base_predictions.clear()
                    save_data(data)
                    log_activity(
                        "Direct Stock Edit",
                        f"Set '{edit_veg}' stock to {new_stock_kg:.2f} kg, age {new_age_days}d ({scope_txt})",
                    )
                    st.success(f"Updated '{edit_veg}' to {new_stock_kg:.2f} kg (age: {new_age_days} day(s)).")
                    st.rerun()

        with col_del:
            st.subheader("Delete Vegetable from Inventory (Admin Only)")
            if is_admin:
                default_del_idx = veg_list.index("Bell Pepper") if "Bell Pepper" in veg_list else 0
                del_inv_veg = st.selectbox(
                    "Select Vegetable to Remove",
                    veg_list,
                    index=default_del_idx,
                    format_func=lambda v: f"{v} ({cat_map.get(v, 'General Vegetable')})",
                    key="inv_del_veg",
                )

                with st.form("inv_delete_veg_form"):
                    confirm_inv_del = st.checkbox(f"Remove '{del_inv_veg}' completely", key="confirm_inv_del_box")
                    if st.form_submit_button("Delete Vegetable", type="secondary"):
                        if not confirm_inv_del:
                            st.warning("Please check the confirmation box first.")
                        else:
                            data = data[data["Vegetable"] != del_inv_veg].reset_index(drop=True)
                            st.session_state.veg_catalog = [
                                item for item in st.session_state.veg_catalog if item["Vegetable"] != del_inv_veg
                            ]
                            save_catalog_to_disk(st.session_state.veg_catalog)
                            compute_base_predictions.clear()
                            save_data(data)
                            log_activity("Delete Vegetable", f"Admin removed '{del_inv_veg}' from inventory")
                            st.success(f"Removed '{del_inv_veg}' from inventory.")
                            st.rerun()
            else:
                st.warning(
                    "🔒 Stricter Role Rule: **Staff** accounts can edit stock and add records, "
                    "but only **Admin** accounts can permanently delete vegetables."
                )

    st.subheader("Add Weekly Sales & Stock Record")
    with st.form("inventory_update_form"):
        veg_list_form = sorted(data["Vegetable"].dropna().unique())
        if veg_list_form:
            sel_v = st.selectbox(
                "Select Vegetable",
                veg_list_form,
                format_func=lambda v: f"{v} ({cat_map.get(v, 'General Vegetable')})",
                key="weekly_add_veg",
            )
            sel_v_rows = data[data["Vegetable"] == sel_v].sort_values("Week")
            next_wk_default = int(sel_v_rows["Week"].max()) + 1
            prev_stock_val = float(sel_v_rows["Stock_kg"].iloc[-1])

            wk_num = st.number_input("Week Number", min_value=1, value=next_wk_default, step=1)
            s_kg = st.number_input("Sales (kg)", min_value=0.0, max_value=1000.0, value=50.0)
            auto_deduct = st.checkbox(
                f"Auto-calculate remaining stock from previous stock ({prev_stock_val:.2f} kg - Sales + Restock)",
                value=False,
            )
            restock_add_kg = st.number_input("Restock Added (kg, used if auto-calculate is checked)", min_value=0.0, max_value=1000.0, value=0.0)
            st_kg = st.number_input("Manual Available Stock (kg, used if auto-calculate is unchecked)", min_value=0.0, max_value=1000.0, value=0.0)
            allow_dup_wk = st.checkbox("Allow overwriting/duplicating an existing Week number for this vegetable", value=False)

            if st.form_submit_button("Save Record to CSV", type="primary"):
                dup_exists = ((data["Vegetable"] == sel_v) & (data["Week"] == int(wk_num))).any()
                if dup_exists and not allow_dup_wk:
                    st.error(
                        f"Week {int(wk_num)} already exists for '{sel_v}'. "
                        "Use a new Week number or check 'Allow overwriting/duplicating' above."
                    )
                else:
                    final_stock = max(0.0, prev_stock_val - float(s_kg) + float(restock_add_kg)) if auto_deduct else float(st_kg)
                    prev_s = float(sel_v_rows["Sales_kg"].iloc[-1])
                    new_entry = pd.DataFrame(
                        [
                            {
                                "Vegetable": sel_v,
                                "Week": int(wk_num),
                                "Sales_kg": float(s_kg),
                                "Stock_kg": round(final_stock, 2),
                                "Prev_Sales_kg": prev_s,
                            }
                        ]
                    )
                    data = pd.concat([data, new_entry], ignore_index=True)
                    for item in st.session_state.veg_catalog:
                        if item["Vegetable"] == sel_v:
                            item["Batch Age (Days)"] = 1
                    save_catalog_to_disk(st.session_state.veg_catalog)
                    compute_base_predictions.clear()
                    save_data(data)
                    log_activity(
                        "Add Weekly Record",
                        f"Week {wk_num} for '{sel_v}': sales {s_kg:.2f} kg, stock {final_stock:.2f} kg",
                    )
                    st.success(f"Saved Week {wk_num} record for {sel_v} (Stock: {final_stock:.2f} kg).")
                    st.rerun()
        else:
            st.info("No vegetables left in inventory. Add a vegetable under Vegetable Management.")


# =========================================================
# 5. HISTORICAL SALES (ADMIN-ONLY RESET WITH CONFIRMATION)
# =========================================================
elif menu == "5. Historical Sales":
    render_banner("Historical Sales Records", "Search by vegetable or date, review past weekly and monthly sales, or reset dataset (Admin only).")

    top_h1, top_h2 = st.columns([2, 2])
    with top_h1:
        uploaded_hist_csv = st.file_uploader("Import Historical Sales CSV", type=["csv"], key="hist_csv_uploader")
        if uploaded_hist_csv is not None:
            imported_df = normalize_df(pd.read_csv(uploaded_hist_csv))
            if not imported_df.empty:
                compute_base_predictions.clear()
                save_data(imported_df)
                log_activity("Import CSV", f"Loaded {len(imported_df):,} rows from '{uploaded_hist_csv.name}'")
                st.success(f"Imported {len(imported_df):,} rows from '{uploaded_hist_csv.name}'.")
                st.rerun()
    with top_h2:
        if is_admin:
            if st.button("Reset Dataset", use_container_width=True, key="btn_reset_hist"):
                st.session_state.confirm_reset_hist = True
                st.rerun()
        else:
            st.info("🔒 Dataset Reset is restricted to **Admin** users.")

    if is_admin and st.session_state.confirm_reset_hist:
        st.warning("Are you sure you want to reset? This will restore the default 100,000-row benchmark dataset and discard current changes.")
        yn_col1, yn_col2 = st.columns(2)
        with yn_col1:
            if st.button("Yes", type="primary", use_container_width=True, key="btn_confirm_yes_hist"):
                perform_default_reset()
                st.session_state.confirm_reset_hist = False
                st.success("Reset complete: restored default 100,000-row dataset.")
                st.rerun()
        with yn_col2:
            if st.button("No", use_container_width=True, key="btn_confirm_no_hist"):
                st.session_state.confirm_reset_hist = False
                st.info("Reset cancelled.")
                st.rerun()

    hist_with_cat = attach_category(attach_date(data), cat_map)

    s_col1, s_col2 = st.columns(2)
    with s_col1:
        search_veg_query = st.text_input("Search Vegetable", placeholder="Type vegetable name (e.g. Bitter Gourd)...", key="hist_search_veg")
    with s_col2:
        search_date_query = st.text_input("Search Date (YYYY-MM-DD)", placeholder="Type date (e.g. 2026-01-05)...", key="hist_search_date")

    cat_opts_hist = ["All Categories"] + sorted(hist_with_cat["Category"].dropna().unique())
    sel_hist_cat = st.selectbox("Filter by Category", options=cat_opts_hist, key="hist_cat_filter")
    if sel_hist_cat != "All Categories":
        hist_with_cat = hist_with_cat[hist_with_cat["Category"] == sel_hist_cat]

    if search_veg_query.strip():
        q_veg = search_veg_query.strip().lower()
        hist_with_cat = hist_with_cat[hist_with_cat["Vegetable"].str.lower().str.contains(q_veg, na=False)]

    if search_date_query.strip():
        q_date = search_date_query.strip().lower()
        hist_with_cat = hist_with_cat[hist_with_cat["Date"].astype(str).str.lower().str.contains(q_date, na=False)]

    tab_wk, tab_mo = st.tabs(["Weekly Historical Sales", "Monthly Aggregated Sales"])

    with tab_wk:
        veg_opts_hist = sorted(hist_with_cat["Vegetable"].unique())
        veg_filter = st.multiselect("Filter vegetables", options=veg_opts_hist, default=veg_opts_hist)
        filtered = hist_with_cat[hist_with_cat["Vegetable"].isin(veg_filter)].sort_values(["Vegetable", "Week"])
        st.dataframe(filtered.head(5000), use_container_width=True)
        if len(filtered) > 5000:
            st.caption(f"Showing first 5,000 of {len(filtered):,} matching rows for smooth table rendering.")

    with tab_mo:
        if not hist_with_cat.empty:
            monthly_df = hist_with_cat.copy()
            monthly_df["Month"] = ((monthly_df["Week"] - 1) // 4) + 1
            grouped_mo = (
                monthly_df.groupby(["Vegetable", "Category", "Month"], as_index=False)
                .agg(
                    Start_Date=("Date", "min"),
                    Total_Sales_kg=("Sales_kg", "sum"),
                    Avg_Stock_kg=("Stock_kg", "mean"),
                )
            )
            st.dataframe(grouped_mo, use_container_width=True)
        else:
            st.info("No historical sales data available.")


# =========================================================
# 6. WEEKLY PREDICTIONS
# =========================================================
elif menu == "6. Weekly Predictions":
    render_banner(
        "Weekly Demand Prediction",
        f"Linear Regression forecast + seasonal rule multiplier ({st.session_state.season_weather}) & perishability-capped reorder.",
    )

    veg_opts = sorted(data["Vegetable"].unique())
    if not veg_opts:
        st.info("No vegetable records available for weekly prediction.")
    else:
        selected_veg = st.selectbox(
            "Select Vegetable",
            veg_opts,
            format_func=lambda v: f"{v} ({cat_map.get(v, 'General Vegetable')})",
        )
        veg_data = data[data["Vegetable"] == selected_veg].sort_values("Week")
        row = summary_df[summary_df["Vegetable"] == selected_veg].iloc[0]

        last_wk = int(row["Last Week"])
        next_wk = int(row["Next Week"])
        last_sales = float(row["Last Week Sales (kg)"])
        pred_next = float(row["Predicted Next Week (kg)"])
        diff_wk = float(row["Vs Last Week (kg)"])
        pct_wk = float(row["Vs Last Week (%)"])
        avail = float(row["Available Stock (kg)"])
        suggested_reorder = float(row["Suggested Reorder Qty (kg)"])
        reorder_php = float(row["Estimated Reorder Cost (PHP)"])
        shelf_days = int(row["Shelf Life (Days)"])

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Available Stock", f"{avail:.2f} kg")
            st.caption(f"Available Stock (Shelf Life: {shelf_days}d)")
        with c2:
            st.metric(
                f"Predicted Demand (Week {next_wk})",
                f"{pred_next:.2f} kg",
                delta=f"{diff_wk:+.2f} kg ({pct_wk:+.1f}%) vs Week {last_wk}",
            )
            st.caption(f"Predicted Demand (Week {next_wk} | {row['Season Factor']})")
        with c3:
            st.metric("Smart Reorder Qty", f"{suggested_reorder:.2f} kg")
            st.caption(f"Smart Reorder (Est. ₱{reorder_php:,.2f})")
        with c4:
            st.metric("Status", row["Status"])
            st.caption(f"Status ({row['Perishability Alert']})")

        if diff_wk > 0:
            st.info(
                f"**Weekly Comparison ({st.session_state.season_weather}):** Next Week (Week {next_wk}) predicted demand is "
                f"**{diff_wk:.2f} kg (+{pct_wk:.1f}%) higher** than Last Week (Week {last_wk}: **{last_sales:.2f} kg**). "
                f"Recommended reorder: **{suggested_reorder:.2f} kg** (**₱{reorder_php:,.2f}**)."
            )
        elif diff_wk < 0:
            st.info(
                f"**Weekly Comparison ({st.session_state.season_weather}):** Next Week (Week {next_wk}) predicted demand is "
                f"**{abs(diff_wk):.2f} kg ({pct_wk:.1f}%) lower** than Last Week (Week {last_wk}: **{last_sales:.2f} kg**). "
                f"Recommended reorder: **{suggested_reorder:.2f} kg** (**₱{reorder_php:,.2f}**)."
            )
        else:
            st.info(f"**Weekly Comparison:** Next Week predicted demand is **equal** to Last Week (**{last_sales:.2f} kg**).")

        plot_veg_df = veg_data.tail(100)
        plt.style.use(mpl_style)
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(plot_veg_df["Week"], plot_veg_df["Sales_kg"], marker="o", markersize=3, color="#16a34a", linewidth=1.8, label="Historical Sales (kg)")
        ax.plot(plot_veg_df["Week"], plot_veg_df["Stock_kg"], marker="s", markersize=3, color="#0284c7", linewidth=1.8, label="Stock (kg)")
        ax.plot(
            [last_wk, next_wk],
            [last_sales, pred_next],
            linestyle="--",
            marker="D",
            color="#ea580c",
            linewidth=2,
            label=f"Predicted Demand (Week {next_wk} | {row['Season Factor']})",
        )
        max_y = max(1000.0, float(plot_veg_df["Sales_kg"].max()), float(plot_veg_df["Stock_kg"].max()), pred_next)
        ax.set_ylim(0, max_y)
        ax.set_xlabel("Week Number")
        ax.set_ylabel("Quantity (kg)")
        ax.set_title(f"{selected_veg} ({cat_map.get(selected_veg, 'General Vegetable')}) — Weekly Sales & Next Week Prediction (0–1,000 kg)")
        ax.legend()
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)

        st.subheader("All Vegetables Weekly Comparison & Smart Reorder")
        wk_comp_df = attach_category(
            summary_df[
                [
                    "Vegetable",
                    "Shelf Life (Days)",
                    "Season Factor",
                    "Last Week Sales (kg)",
                    "Predicted Next Week (kg)",
                    "Available Stock (kg)",
                    "Suggested Reorder Qty (kg)",
                    "Estimated Reorder Cost (PHP)",
                    "Status",
                ]
            ],
            cat_map,
        )
        st.dataframe(wk_comp_df, use_container_width=True)


# =========================================================
# 7. MONTHLY PREDICTIONS
# =========================================================
elif menu == "7. Monthly Predictions":
    render_banner(
        "Monthly Demand Prediction",
        f"4-week demand projection ({st.session_state.season_weather}) compared with the previous 4 weeks.",
    )

    if not summary_df.empty:
        mo_comp_df = attach_category(
            summary_df[
                [
                    "Vegetable",
                    "Season Factor",
                    "Last 4 Weeks Sales (kg)",
                    "Predicted Next Month (kg)",
                    "Vs Prev Month (kg)",
                    "Available Stock (kg)",
                ]
            ],
            cat_map,
        )
        st.dataframe(mo_comp_df, use_container_width=True)

        plt.style.use(mpl_style)
        fig, ax = plt.subplots(figsize=(10, 4))
        x_idx = np.arange(len(mo_comp_df))
        width = 0.35
        ax.bar(x_idx - width / 2, mo_comp_df["Last 4 Weeks Sales (kg)"], width, color="#94a3b8", label="Previous Month (4 Weeks)")
        ax.bar(x_idx + width / 2, mo_comp_df["Predicted Next Month (kg)"], width, color="#16a34a", label="Predicted Next Month (4 Weeks)")
        max_y_m = max(1000.0, float(mo_comp_df["Last 4 Weeks Sales (kg)"].max()), float(mo_comp_df["Predicted Next Month (kg)"].max()))
        ax.set_ylim(0, max_y_m)
        ax.set_xticks(x_idx)
        ax.set_xticklabels(mo_comp_df["Vegetable"], rotation=35, ha="right")
        ax.set_ylabel("Quantity (kg)")
        ax.set_title("Monthly Demand Comparison (0–1,000 kg)")
        ax.legend()
        ax.grid(True, axis="y", alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)
    else:
        st.info("No monthly prediction data available.")


# =========================================================
# 8. STOCK SHORTAGE & SMART REORDER
# =========================================================
elif menu == "8. Stock Shortage":
    render_banner(
        "Stock Shortage, Perishability & Smart Reorder Suggestions",
        "Restock alerts, shelf-life spoilage risk, peso cost impact, and perishability-capped reorder quantities.",
    )

    s_col1, s_col2, s_col3 = st.columns(3)
    with s_col1:
        short_filter = st.selectbox(
            "Show Status",
            ["All", "RESTOCK NEEDED", "SUFFICIENT STOCK"],
            key="short_status_filter",
        )
    with s_col2:
        short_cat_filter = st.selectbox(
            "Filter by Category",
            ["All Categories"] + sorted(set(cat_map.values())),
            key="short_cat_filter",
        )
    with s_col3:
        short_sort = st.selectbox(
            "Sort Alerts By",
            ["Suggested Reorder Qty (kg)", "Estimated Reorder Cost (PHP)", "Vegetable", "Available Stock (kg)"],
            key="short_sort_by",
        )

    shortage_view_df = filter_and_sort_summary(summary_df, status_filter=short_filter, sort_by=short_sort)
    if not shortage_view_df.empty:
        shortage_view_df = attach_category(shortage_view_df, cat_map)
        if short_cat_filter != "All Categories":
            shortage_view_df = shortage_view_df[shortage_view_df["Category"] == short_cat_filter]

    if not shortage_view_df.empty:
        for _, r in shortage_view_df.iterrows():
            shelf_note = (
                f"Shelf Life: {r['Shelf Life (Days)']}d ({r['Days Left']}d left — {r['Perishability Alert']} | "
                f"At-Risk: ₱{r['At-Risk Spoilage Value (PHP)']:,.2f})"
            )
            if r["Status"] == "RESTOCK NEEDED":
                st.error(
                    f"**{r['Vegetable']} ({r['Category']}) — RESTOCK NEEDED** | Stock: {r['Available Stock (kg)']:.2f} kg | "
                    f"Predicted ({r['Season Factor']}): {r['Predicted Next Week (kg)']:.2f} kg | "
                    f"Reorder: **{r['Suggested Reorder Qty (kg)']:.2f} kg** (**₱{r['Estimated Reorder Cost (PHP)']:,.2f}**) | *{shelf_note}*"
                )
            else:
                st.success(
                    f"**{r['Vegetable']} ({r['Category']}) — SUFFICIENT STOCK** | Stock: {r['Available Stock (kg)']:.2f} kg | "
                    f"Predicted ({r['Season Factor']}): {r['Predicted Next Week (kg)']:.2f} kg | "
                    f"Reorder: 0.00 kg | *{shelf_note}*"
                )

        st.dataframe(
            shortage_view_df[
                [
                    "Vegetable",
                    "Category",
                    "Shelf Life (Days)",
                    "Perishability Alert",
                    "Available Stock (kg)",
                    "Predicted Next Week (kg)",
                    "Suggested Reorder Qty (kg)",
                    "Estimated Reorder Cost (PHP)",
                    "At-Risk Spoilage Value (PHP)",
                    "Status",
                ]
            ],
            use_container_width=True,
        )
    else:
        st.info("No items match the current shortage filter.")


# =========================================================
# 9. ANALYTICS & REPORTS (80/20 TRAIN-TEST SPLIT EVALUATION)
# =========================================================
elif menu == "9. Analytics & Reports":
    render_banner(
        "Analytics & Reports",
        "80/20 train-test evaluation metrics (unseen test split), scatter plots (0–1,000 kg), Admin dataset controls, and CSV export.",
    )

    st.caption(
        f"**Storage Mode:** `{st.session_state.storage_mode}` | "
        f"**Dataset Size:** {len(data):,} rows across {data['Vegetable'].nunique()} vegetables *(Default 100k is a benchmark/stress-test dataset; upload custom CSV for real store POS data)* | "
        f"**Season Factor:** `{st.session_state.season_weather}`"
    )

    act_col1, act_col2, act_col3 = st.columns(3)
    with act_col1:
        if is_admin:
            if st.button("Generate Fresh 100,000-Row Dataset", type="primary", use_container_width=True):
                fresh_df = generate_hundred_thousand_rows_df(seed=42, n_weeks=5000)
                compute_base_predictions.clear()
                save_data(fresh_df)
                log_activity("Generate 100k Dataset", f"Admin generated {len(fresh_df):,} benchmark rows (20 vegetables x 5,000 weeks)")
                st.success(f"Generated {len(fresh_df):,} rows of benchmark inventory & demand data.")
                st.rerun()
        else:
            st.info("🔒 Generate 100k Dataset: Admin only")
    with act_col2:
        if is_admin:
            if st.button("Reset to Default 100k Dataset", use_container_width=True, key="btn_reset_100k"):
                st.session_state.confirm_reset_analytics = True
                st.rerun()
        else:
            st.info("🔒 Reset Dataset: Admin only")
    with act_col3:
        uploaded_csv = st.file_uploader("Upload Custom CSV", type=["csv"], key="analytics_csv_uploader")
        if uploaded_csv is not None:
            custom_df = normalize_df(pd.read_csv(uploaded_csv))
            if not custom_df.empty:
                compute_base_predictions.clear()
                save_data(custom_df)
                log_activity("Upload Custom CSV", f"Replaced dataset with {len(custom_df):,} rows from '{uploaded_csv.name}'")
                st.success(f"Loaded {len(custom_df):,} rows from '{uploaded_csv.name}'.")
                st.rerun()

    if is_admin and st.session_state.confirm_reset_analytics:
        st.warning("Are you sure you want to reset? This will restore the default 100,000-row benchmark dataset and discard current changes.")
        r_col1, r_col2 = st.columns(2)
        with r_col1:
            if st.button("Yes", type="primary", use_container_width=True, key="btn_confirm_yes_analytics"):
                perform_default_reset()
                st.session_state.confirm_reset_analytics = False
                st.success("Reset back to default 100,000-row benchmark dataset.")
                st.rerun()
        with r_col2:
            if st.button("No", use_container_width=True, key="btn_confirm_no_analytics"):
                st.session_state.confirm_reset_analytics = False
                st.info("Reset cancelled.")
                st.rerun()

    features = ["Week", "Stock_kg", "Prev_Sales_kg"]
    if len(data) >= 5:
        X_reg = data[features]
        y_reg = data["Sales_kg"]
        X_train, X_test, y_train, y_test = train_test_split(
            X_reg, y_reg, test_size=0.20, random_state=42
        )
        reg_model = LinearRegression()
        reg_model.fit(X_train, y_train)
        y_test_pred = reg_model.predict(X_test)
        train_r2 = float(r2_score(y_train, reg_model.predict(X_train)))

        mae_val = float(mean_absolute_error(y_test, y_test_pred))
        rmse_val = float(np.sqrt(mean_squared_error(y_test, y_test_pred)))
        r2_val = float(r2_score(y_test, y_test_pred))

        st.subheader("Linear Regression Model Evaluation Metrics (80/20 Unseen Test Split)")
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Test MAE (Mean Absolute Error)", f"{mae_val:.2f} kg")
            st.caption("Test MAE (20% Holdout Set)")
        with m2:
            st.metric("Test RMSE (Root Mean Squared Error)", f"{rmse_val:.2f} kg")
            st.caption("Test RMSE (20% Holdout Set)")
        with m3:
            st.metric("Test R² Score", f"{r2_val:.4f}")
            st.caption(f"Test R² (Train R²: {train_r2:.4f})")

        selected_scatter_vegs = st.multiselect(
            "Filter Vegetable Names in Scatter Plots",
            options=sorted(data["Vegetable"].dropna().unique()),
            default=sorted(data["Vegetable"].dropna().unique())[:8],
        )
        max_pts = min(len(data), 100000)
        point_limit = st.slider(
            "Data Points to Plot in Scatter Graphs",
            min_value=100,
            max_value=max(100, max_pts),
            value=min(20000, max(100, max_pts)),
            step=500,
        )
        scatter_df = data[data["Vegetable"].isin(selected_scatter_vegs)].tail(point_limit)

        plt.style.use(mpl_style)
        cmap = plt.get_cmap("tab20")
        veg_list_sorted = sorted(scatter_df["Vegetable"].dropna().unique())

        for elemgrp in features:
            fig_sc, ax_sc = plt.subplots(figsize=(10, 4.5))
            for idx_v, veg_name in enumerate(veg_list_sorted):
                sub_v = scatter_df[scatter_df["Vegetable"] == veg_name]
                ax_sc.scatter(
                    sub_v[elemgrp],
                    sub_v["Sales_kg"],
                    s=8,
                    alpha=0.5,
                    color=cmap(idx_v % 20),
                    label=veg_name,
                )
            ax_sc.set_ylim(0, max(1000.0, float(scatter_df["Sales_kg"].max()) if not scatter_df.empty else 1000.0))
            ax_sc.set_title(f"VEGETABLE INVENTORY STOCK & DEMAND SCATTER ({elemgrp} vs Sales_kg)")
            ax_sc.set_xlabel(elemgrp)
            ax_sc.set_ylabel("Sales / Demand Quantity (kg)")
            ax_sc.grid(True, alpha=0.25)
            ax_sc.legend(
                title="Vegetable Names",
                bbox_to_anchor=(1.02, 1),
                loc="upper left",
                borderaxespad=0.0,
            )
            fig_sc.tight_layout()
            st.pyplot(fig_sc)

    st.subheader("Summary Report & CSV Export")
    export_summary_df = attach_category(summary_df, cat_map)
    st.dataframe(export_summary_df, use_container_width=True)
    csv_report = export_summary_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Summary Report (CSV)",
        data=csv_report,
        file_name="vegetable_prediction_report.csv",
        mime="text/csv",
        type="primary",
    )
