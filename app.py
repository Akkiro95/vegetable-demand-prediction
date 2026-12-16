import os
import time
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==============================================================================
# 1. APP CONFIGURATION & CONSTANTS
# ==============================================================================
st.set_page_config(
    page_title="Vegetable Inventory & Demand Prediction System",
    page_icon="🥬",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSV_FILE = "vegetable_data.csv"

VEGETABLE_CATALOG_20 = [
    {"Vegetable": "Tomato", "Category": "Fruit Vegetable", "Reorder_Level_kg": 120.0, "Unit_Price": 65.0},
    {"Vegetable": "Onion", "Category": "Bulb Vegetable", "Reorder_Level_kg": 150.0, "Unit_Price": 90.0},
    {"Vegetable": "Garlic", "Category": "Bulb Vegetable", "Reorder_Level_kg": 90.0, "Unit_Price": 140.0},
    {"Vegetable": "Potato", "Category": "Root Vegetable", "Reorder_Level_kg": 180.0, "Unit_Price": 75.0},
    {"Vegetable": "Carrot", "Category": "Root Vegetable", "Reorder_Level_kg": 110.0, "Unit_Price": 70.0},
    {"Vegetable": "Cabbage", "Category": "Leafy Vegetable", "Reorder_Level_kg": 130.0, "Unit_Price": 55.0},
    {"Vegetable": "Pechay (Bok Choy)", "Category": "Leafy Vegetable", "Reorder_Level_kg": 100.0, "Unit_Price": 45.0},
    {"Vegetable": "Spinach (Alugbati)", "Category": "Leafy Vegetable", "Reorder_Level_kg": 80.0, "Unit_Price": 40.0},
    {"Vegetable": "Eggplant (Talong)", "Category": "Fruit Vegetable", "Reorder_Level_kg": 120.0, "Unit_Price": 60.0},
    {"Vegetable": "Bitter Gourd (Ampalaya)", "Category": "Fruit Vegetable", "Reorder_Level_kg": 95.0, "Unit_Price": 85.0},
    {"Vegetable": "Squash (Kalabasa)", "Category": "Fruit Vegetable", "Reorder_Level_kg": 140.0, "Unit_Price": 42.0},
    {"Vegetable": "Okra", "Category": "Fruit Vegetable", "Reorder_Level_kg": 75.0, "Unit_Price": 50.0},
    {"Vegetable": "String Beans (Sitaw)", "Category": "Pod Vegetable", "Reorder_Level_kg": 90.0, "Unit_Price": 65.0},
    {"Vegetable": "Bell Pepper", "Category": "Fruit Vegetable", "Reorder_Level_kg": 85.0, "Unit_Price": 130.0},
    {"Vegetable": "Chili Pepper (Siling Labuyo)", "Category": "Spice Vegetable", "Reorder_Level_kg": 50.0, "Unit_Price": 160.0},
    {"Vegetable": "Ginger (Luya)", "Category": "Rhizome Vegetable", "Reorder_Level_kg": 80.0, "Unit_Price": 95.0},
    {"Vegetable": "Radish (Labanos)", "Category": "Root Vegetable", "Reorder_Level_kg": 70.0, "Unit_Price": 50.0},
    {"Vegetable": "Sweet Corn", "Category": "Grain/Cob Vegetable", "Reorder_Level_kg": 110.0, "Unit_Price": 48.0},
    {"Vegetable": "Cauliflower", "Category": "Flower Vegetable", "Reorder_Level_kg": 75.0, "Unit_Price": 110.0},
    {"Vegetable": "Broccoli", "Category": "Flower Vegetable", "Reorder_Level_kg": 75.0, "Unit_Price": 125.0},
]

DEFAULT_USERS = {
    "admin": {"password": "123", "role": "Admin", "full_name": "System Administrator"},
    "staff": {"password": "123", "role": "Staff", "full_name": "Inventory Staff"},
}

MENU_ITEMS = [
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
]

# ==============================================================================
# 2. SESSION STATE & THEME MANAGEMENT
# ==============================================================================
if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "Light"
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = ""
if "role" not in st.session_state:
    st.session_state.role = ""
if "users" not in st.session_state:
    st.session_state.users = {k: v.copy() for k, v in DEFAULT_USERS.items()}
if "veg_catalog" not in st.session_state:
    st.session_state.veg_catalog = [item.copy() for item in VEGETABLE_CATALOG_20]
if "audit_logs" not in st.session_state:
    st.session_state.audit_logs = []
if "storage_mode" not in st.session_state:
    st.session_state.storage_mode = "Active Session"
if "active_menu" not in st.session_state:
    st.session_state.active_menu = "1. Dashboard"


def log_activity(action: str, details: str) -> None:
    actor = st.session_state.username if st.session_state.logged_in else "Guest"
    st.session_state.audit_logs.insert(
        0,
        {
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "User": actor,
            "Action": action,
            "Details": details,
        },
    )
    st.session_state.audit_logs = st.session_state.audit_logs[:200]


def apply_theme() -> dict:
    is_dark = st.session_state.theme_mode == "Dark"
    if is_dark:
        palette = {
            "bg": "#0F172A",
            "card_bg": "#1E293B",
            "text": "#F8FAFC",
            "muted": "#94A3B8",
            "border": "#334155",
            "accent": "#22C55E",
            "plot_bg": "#1E293B",
            "grid": "#334155",
        }
    else:
        palette = {
            "bg": "#F8FAFC",
            "card_bg": "#FFFFFF",
            "text": "#0F172A",
            "muted": "#475569",
            "border": "#CBD5E1",
            "accent": "#16A34A",
            "plot_bg": "#FFFFFF",
            "grid": "#E2E8F0",
        }

    st.markdown(
        f"""
        <style>
            .stApp {{
                background-color: {palette["bg"]};
                color: {palette["text"]};
            }}
            [data-testid="stSidebar"] {{
                background-color: {palette["card_bg"]};
                border-right: 1px solid {palette["border"]};
            }}
            .kpi-card {{
                background-color: {palette["card_bg"]};
                border: 1px solid {palette["border"]};
                border-radius: 10px;
                padding: 14px 16px;
                margin-bottom: 8px;
            }}
            .kpi-title {{
                font-size: 0.82rem;
                color: {palette["muted"]};
                margin-bottom: 4px;
            }}
            .kpi-value {{
                font-size: 1.45rem;
                font-weight: 700;
                color: {palette["text"]};
            }}
            .kpi-sub {{
                font-size: 0.78rem;
                color: {palette["accent"]};
                margin-top: 2px;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    return palette


def render_theme_toggle(location_key: str) -> None:
    cols = st.columns([1, 1, 3])
    with cols[0]:
        if st.button("☀️ Light", key=f"light_{location_key}", use_container_width=True):
            st.session_state.theme_mode = "Light"
            st.rerun()
    with cols[1]:
        if st.button("🌙 Dark", key=f"dark_{location_key}", use_container_width=True):
            st.session_state.theme_mode = "Dark"
            st.rerun()


def render_kpi_card(title: str, value: str, subtitle: str = "") -> None:
    sub_html = f'<div class="kpi-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-title">{title}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# 3. DATASET GENERATION, NORMALIZATION & STORAGE
# ==============================================================================
def generate_hundred_thousand_rows_df(seed: int = 42, n_weeks: int = 5000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    veg_names = [item["Vegetable"] for item in VEGETABLE_CATALOG_20]
    n_vegs = len(veg_names)

    weeks = np.repeat(np.arange(1, n_weeks + 1, dtype=np.int32), n_vegs)
    vegetables = np.tile(np.array(veg_names, dtype=object), n_weeks)

    base_demand = np.tile(np.linspace(80.0, 260.0, n_vegs), n_weeks)
    veg_index_tile = np.tile(np.arange(n_vegs, dtype=np.float64), n_weeks)
    seasonal_wave = 28.0 * np.sin((2.0 * np.pi * (weeks % 52)) / 52.0 + veg_index_tile * 0.35)
    long_trend = 0.008 * weeks
    noise = rng.normal(0.0, 14.0, size=len(weeks))

    sales_kg = np.clip(base_demand + seasonal_wave + long_trend + noise, 10.0, 950.0)
    stock_multiplier = rng.uniform(0.65, 1.85, size=len(weeks))
    stock_kg = np.clip(sales_kg * stock_multiplier + rng.normal(0.0, 10.0, size=len(weeks)), 0.0, 1200.0)

    df = pd.DataFrame(
        {
            "Vegetable": vegetables,
            "Week": weeks,
            "Sales_kg": np.round(sales_kg, 2),
            "Stock_kg": np.round(stock_kg, 2),
        }
    )
    df = df.sort_values(["Vegetable", "Week"]).reset_index(drop=True)
    df["Prev_Sales_kg"] = df.groupby("Vegetable")["Sales_kg"].shift(1)
    first_mask = df["Prev_Sales_kg"].isna()
    df.loc[first_mask, "Prev_Sales_kg"] = df.loc[first_mask, "Sales_kg"]
    df["Prev_Sales_kg"] = np.round(df["Prev_Sales_kg"].astype(float), 2)
    return df[["Vegetable", "Week", "Sales_kg", "Stock_kg", "Prev_Sales_kg"]]


def normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    required_cols = ["Vegetable", "Week", "Sales_kg", "Stock_kg", "Prev_Sales_kg"]
    out = df.copy()
    for col in required_cols:
        if col not in out.columns:
            out[col] = 0 if col == "Week" else 0.0

    out["Vegetable"] = out["Vegetable"].astype(str).str.strip()
    out = out[out["Vegetable"] != ""]
    out["Week"] = pd.to_numeric(out["Week"], errors="coerce").fillna(1).astype(int).clip(lower=1)
    out["Sales_kg"] = pd.to_numeric(out["Sales_kg"], errors="coerce").fillna(0.0).clip(lower=0.0)
    out["Stock_kg"] = pd.to_numeric(out["Stock_kg"], errors="coerce").fillna(0.0).clip(lower=0.0)
    out["Prev_Sales_kg"] = pd.to_numeric(out["Prev_Sales_kg"], errors="coerce").fillna(0.0).clip(lower=0.0)

    out = out.sort_values(["Vegetable", "Week"]).reset_index(drop=True)
    return out[required_cols]


def save_data(df: pd.DataFrame) -> None:
    clean_df = normalize_df(df)
    st.session_state.veg_df = clean_df
    try:
        clean_df.to_csv(CSV_FILE, index=False)
        st.session_state.storage_mode = f"Disk CSV ({CSV_FILE})"
    except Exception:
        st.session_state.storage_mode = "Active Session (Cloud/Memory)"


def load_data() -> pd.DataFrame:
    if "veg_df" in st.session_state and isinstance(st.session_state.veg_df, pd.DataFrame):
        return normalize_df(st.session_state.veg_df)

    if os.path.exists(CSV_FILE):
        try:
            df = normalize_df(pd.read_csv(CSV_FILE))
            if not df.empty:
                st.session_state.veg_df = df
                st.session_state.storage_mode = f"Disk CSV ({CSV_FILE})"
                return df
        except Exception:
            pass

    df = generate_hundred_thousand_rows_df(seed=42, n_weeks=5000)
    save_data(df)
    return df


# ==============================================================================
# 4. FORECASTING, METRICS & CATEGORY HELPERS
# ==============================================================================
def get_category_map(data: pd.DataFrame) -> dict[str, str]:
    cat_map = {item["Vegetable"]: item["Category"] for item in st.session_state.veg_catalog}
    for veg_name in data["Vegetable"].dropna().unique():
        cat_map.setdefault(veg_name, "General Vegetable")
    return cat_map


def attach_category(df: pd.DataFrame, cat_map: dict[str, str]) -> pd.DataFrame:
    if df.empty or "Vegetable" not in df.columns:
        return df.copy()
    out = df.copy()
    if "Category" in out.columns:
        out["Category"] = out["Vegetable"].map(cat_map).fillna(out["Category"]).fillna("General Vegetable")
    else:
        out.insert(1, "Category", out["Vegetable"].map(cat_map).fillna("General Vegetable"))
    return out


def get_reorder_map() -> dict[str, float]:
    return {item["Vegetable"]: float(item.get("Reorder_Level_kg", 80.0)) for item in st.session_state.veg_catalog}


@st.cache_data(show_spinner=False)
def compute_predictions(df: pd.DataFrame, reorder_tuple: tuple[tuple[str, float], ...]) -> dict:
    clean = normalize_df(df)
    reorder_map = dict(reorder_tuple)

    features = ["Week", "Stock_kg", "Prev_Sales_kg"]
    X_all = clean[features]
    y_all = clean["Sales_kg"]

    model = LinearRegression()
    model.fit(X_all, y_all)

    y_pred_all = np.clip(model.predict(X_all), 0.0, None)
    mae = float(mean_absolute_error(y_all, y_pred_all))
    rmse = float(np.sqrt(mean_squared_error(y_all, y_pred_all)))
    r2 = float(r2_score(y_all, y_pred_all)) if len(y_all) > 1 else 0.0

    rows = []
    for veg_name, grp in clean.groupby("Vegetable", sort=True):
        grp_sorted = grp.sort_values("Week")
        latest = grp_sorted.iloc[-1]

        last_week = int(latest["Week"])
        last_sales = float(latest["Sales_kg"])
        avail_stock = float(latest["Stock_kg"])

        next_week = last_week + 1
        next_prev_sales = last_sales
        x_next = pd.DataFrame(
            [{"Week": next_week, "Stock_kg": avail_stock, "Prev_Sales_kg": next_prev_sales}]
        )
        pred_next_week = float(np.clip(model.predict(x_next)[0], 0.0, None))

        # 4-week monthly forecast roll-forward
        sim_stock = avail_stock
        sim_prev_sales = last_sales
        monthly_sum = 0.0
        for step in range(1, 5):
            w_step = last_week + step
            x_step = pd.DataFrame(
                [{"Week": w_step, "Stock_kg": sim_stock, "Prev_Sales_kg": sim_prev_sales}]
            )
            p_step = float(np.clip(model.predict(x_step)[0], 0.0, None))
            monthly_sum += p_step
            sim_prev_sales = p_step
            sim_stock = max(0.0, sim_stock - p_step)

        reorder_buf = float(reorder_map.get(veg_name, 80.0))
        required_stock = pred_next_week + reorder_buf
        shortage_kg = max(0.0, round(required_stock - avail_stock, 2))
        status = "RESTOCK NEEDED" if avail_stock < required_stock else "SUFFICIENT STOCK"

        rows.append(
            {
                "Vegetable": veg_name,
                "Latest Week": last_week,
                "Available Stock (kg)": round(avail_stock, 2),
                "Last Week Sales (kg)": round(last_sales, 2),
                "Predicted Next Week (kg)": round(pred_next_week, 2),
                "Vs Last Week (kg)": round(pred_next_week - last_sales, 2),
                "Predicted Next Month (4W kg)": round(monthly_sum, 2),
                "Reorder Buffer (kg)": round(reorder_buf, 2),
                "Additional Stock Needed (kg)": shortage_kg,
                "Status": status,
            }
        )

    summary_df = pd.DataFrame(rows)
    if summary_df.empty:
        summary_df = pd.DataFrame(
            columns=[
                "Vegetable",
                "Latest Week",
                "Available Stock (kg)",
                "Last Week Sales (kg)",
                "Predicted Next Week (kg)",
                "Vs Last Week (kg)",
                "Predicted Next Month (4W kg)",
                "Reorder Buffer (kg)",
                "Additional Stock Needed (kg)",
                "Status",
            ]
        )

    return {
        "summary_df": summary_df,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "model": model,
    }


def filter_and_sort_summary(
    summary_df: pd.DataFrame, status_filter: str = "All", sort_by: str = "Additional Stock Needed (kg)"
) -> pd.DataFrame:
    if summary_df.empty:
        return summary_df.copy()
    out = summary_df.copy()
    if status_filter in ("RESTOCK NEEDED", "SUFFICIENT STOCK"):
        out = out[out["Status"] == status_filter]
    if sort_by in out.columns:
        ascending = sort_by in ("Vegetable", "Available Stock (kg)")
        out = out.sort_values(sort_by, ascending=ascending).reset_index(drop=True)
    return out


# ==============================================================================
# 5. LOGIN & REGISTRATION SCREEN
# ==============================================================================
def render_auth_screen() -> None:
    palette = apply_theme()
    top_l, top_r = st.columns([6, 2])
    with top_r:
        render_theme_toggle("login")

    st.title("🥬 Vegetable Inventory & Demand Prediction System")
    st.caption("Sign in to manage vegetable stock, historical sales, and linear regression demand forecasts.")

    tab_login, tab_register = st.tabs(["🔐 Login", "📝 Register Account"])

    with tab_login:
        with st.form("login_form"):
            uname = st.text_input("Username", placeholder="admin or staff")
            pwd = st.text_input("Password", type="password", placeholder="123")
            submitted = st.form_submit_button("Login", type="primary", use_container_width=True)

        if submitted:
            u_clean = uname.strip()
            users = st.session_state.users
            if u_clean in users and users[u_clean]["password"] == pwd:
                st.session_state.logged_in = True
                st.session_state.username = u_clean
                st.session_state.role = users[u_clean]["role"]
                st.session_state.active_menu = "1. Dashboard"
                log_activity("Login", f"Signed in as {u_clean} ({st.session_state.role})")
                st.success(f"Welcome, {users[u_clean]['full_name']}!")
                st.rerun()
            else:
                st.error("Invalid username or password.")

        st.info("Demo credentials — Admin: `admin` / `123` | Staff: `staff` / `123`")

    with tab_register:
        with st.form("register_form"):
            new_name = st.text_input("Full Name")
            new_user = st.text_input("New Username")
            new_pass = st.text_input("New Password", type="password")
            new_role = st.selectbox("Role", ["Staff", "Admin"])
            reg_submit = st.form_submit_button("Create Account", use_container_width=True)

        if reg_submit:
            u_key = new_user.strip()
            if not u_key or not new_pass:
                st.warning("Please provide both a username and a password.")
            elif u_key in st.session_state.users:
                st.error("Username already exists.")
            else:
                st.session_state.users[u_key] = {
                    "password": new_pass,
                    "role": new_role,
                    "full_name": new_name.strip() or u_key,
                }
                log_activity("Register User", f"Created account '{u_key}' with role {new_role}")
                st.success(f"Account '{u_key}' created. You can now log in.")


# ==============================================================================
# 6. MAIN APPLICATION
# ==============================================================================
if not st.session_state.logged_in:
    render_auth_screen()
    st.stop()

palette = apply_theme()
data = load_data()
cat_map = get_category_map(data)
reorder_tuple = tuple(sorted(get_reorder_map().items()))
pred_bundle = compute_predictions(data, reorder_tuple)
summary_df = pred_bundle["summary_df"]

with st.sidebar:
    st.markdown(f"### 👤 {st.session_state.username}")
    st.caption(f"Role: **{st.session_state.role}** | {st.session_state.storage_mode}")
    render_theme_toggle("sidebar")
    st.divider()

    selected_menu = st.radio(
        "Navigation",
        MENU_ITEMS,
        index=MENU_ITEMS.index(st.session_state.active_menu) if st.session_state.active_menu in MENU_ITEMS else 0,
        key="nav_radio",
    )
    st.session_state.active_menu = selected_menu

menu = st.session_state.active_menu

if menu == "10. Logout":
    log_activity("Logout", f"User '{st.session_state.username}' logged out")
    st.session_state.logged_in = False
    st.session_state.username = ""
    st.session_state.role = ""
    st.session_state.active_menu = "1. Dashboard"
    st.rerun()

# ==============================================================================
# MODULE 1: DASHBOARD
# ==============================================================================
if menu == "1. Dashboard":
    st.title("📊 Inventory & Demand Forecast Dashboard")
    st.caption("Overview of stock availability, predicted next-week demand, restock alerts, and recent activity.")

    total_vegs = len(summary_df)
    total_stock = float(summary_df["Available Stock (kg)"].sum()) if not summary_df.empty else 0.0
    total_pred_next = float(summary_df["Predicted Next Week (kg)"].sum()) if not summary_df.empty else 0.0
    restock_count = int((summary_df["Status"] == "RESTOCK NEEDED").sum()) if not summary_df.empty else 0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Tracked Vegetables", f"{total_vegs}", "Active catalog items")
    with c2:
        render_kpi_card("Total Available Stock", f"{total_stock:,.1f} kg", "Across all tracked vegetables")
    with c3:
        render_kpi_card("Predicted Next Week", f"{total_pred_next:,.1f} kg", "Linear Regression forecast")
    with c4:
        render_kpi_card("Restock Needed", f"{restock_count}", "Below forecast + reorder buffer")

    st.subheader("Inventory & Forecast Summary by Category")
    if not summary_df.empty:
        dash_summary = attach_category(
            summary_df[
                [
                    "Vegetable",
                    "Available Stock (kg)",
                    "Last Week Sales (kg)",
                    "Predicted Next Week (kg)",
                    "Vs Last Week (kg)",
                    "Additional Stock Needed (kg)",
                    "Status",
                ]
            ],
            cat_map,
        )
        st.dataframe(dash_summary, use_container_width=True)
    else:
        st.info("No summary data available.")

    st.subheader("Recent Activity & Audit Log")
    if st.session_state.audit_logs:
        st.dataframe(pd.DataFrame(st.session_state.audit_logs[:25]), use_container_width=True)
    else:
        st.info("No activity logs recorded yet in this session.")

# ==============================================================================
# MODULE 2: USER MANAGEMENT
# ==============================================================================
elif menu == "2. User Management":
    st.title("👥 User Management")
    st.caption("View user accounts, manage roles (Admin only), and review system audit logs.")

    users_rows = [
        {
            "Username": uname,
            "Full Name": info.get("full_name", uname),
            "Role": info.get("role", "Staff"),
        }
        for uname, info in st.session_state.users.items()
    ]
    st.dataframe(pd.DataFrame(users_rows), use_container_width=True)

    if st.session_state.role == "Admin":
        st.subheader("Add New System User")
        with st.form("admin_add_user"):
            u_full = st.text_input("Full Name")
            u_name = st.text_input("Username")
            u_pass = st.text_input("Password", type="password")
            u_role = st.selectbox("Role", ["Staff", "Admin"])
            u_sub = st.form_submit_button("Add User", type="primary")
        if u_sub:
            clean_u = u_name.strip()
            if not clean_u or not u_pass:
                st.warning("Username and password are required.")
            elif clean_u in st.session_state.users:
                st.error("Username already exists.")
            else:
                st.session_state.users[clean_u] = {
                    "password": u_pass,
                    "role": u_role,
                    "full_name": u_full.strip() or clean_u,
                }
                log_activity("Add User", f"Added '{clean_u}' ({u_role})")
                st.success(f"User '{clean_u}' added.")
                st.rerun()

        st.subheader("Full Audit Log")
        if st.session_state.audit_logs:
            st.dataframe(pd.DataFrame(st.session_state.audit_logs), use_container_width=True)
        else:
            st.info("No audit logs available.")
    else:
        st.info("Staff role has read-only access to user accounts. Switch to an Admin account to add users or view full audit logs.")

# ==============================================================================
# MODULE 3: VEGETABLE MANAGEMENT
# ==============================================================================
elif menu == "3. Vegetable Management":
    st.title("🥕 Vegetable Management")
    st.caption("Manage vegetable categories, reorder buffers, new items, and item removal.")

    cat_filter = st.selectbox(
        "Filter Catalog by Category",
        ["All Categories"] + sorted({item["Category"] for item in st.session_state.veg_catalog}),
    )
    cat_df = pd.DataFrame(st.session_state.veg_catalog)
    if not cat_df.empty and cat_filter != "All Categories":
        cat_df = cat_df[cat_df["Category"] == cat_filter]
    st.dataframe(cat_df, use_container_width=True)

    col_add, col_del = st.columns(2)
    with col_add:
        st.subheader("Add Vegetable")
        with st.form("add_veg_form"):
            v_name = st.text_input("Vegetable Name")
            v_cat = st.selectbox(
                "Category",
                [
                    "Leafy Vegetable",
                    "Root Vegetable",
                    "Fruit Vegetable",
                    "Bulb Vegetable",
                    "Pod Vegetable",
                    "Flower Vegetable",
                    "Spice Vegetable",
                    "Rhizome Vegetable",
                    "Grain/Cob Vegetable",
                    "General Vegetable",
                ],
            )
            v_reorder = st.number_input("Reorder Buffer (kg)", min_value=0.0, value=80.0, step=5.0)
            v_price = st.number_input("Unit Price (₱/kg)", min_value=0.0, value=60.0, step=5.0)
            v_init_stock = st.number_input("Initial Stock (kg)", min_value=0.0, value=100.0, step=5.0)
            v_submit = st.form_submit_button("Save Vegetable", type="primary")

        if v_submit:
            clean_name = v_name.strip()
            existing_names = {x["Vegetable"].lower() for x in st.session_state.veg_catalog}
            if not clean_name:
                st.warning("Please enter a vegetable name.")
            elif clean_name.lower() in existing_names:
                st.error("Vegetable already exists in catalog.")
            else:
                st.session_state.veg_catalog.append(
                    {
                        "Vegetable": clean_name,
                        "Category": v_cat,
                        "Reorder_Level_kg": float(v_reorder),
                        "Unit_Price": float(v_price),
                    }
                )
                max_wk = int(data["Week"].max()) if not data.empty else 1
                new_row = pd.DataFrame(
                    [
                        {
                            "Vegetable": clean_name,
                            "Week": max_wk,
                            "Sales_kg": 0.0,
                            "Stock_kg": float(v_init_stock),
                            "Prev_Sales_kg": 0.0,
                        }
                    ]
                )
                compute_predictions.clear()
                save_data(pd.concat([data, new_row], ignore_index=True))
                log_activity("Add Vegetable", f"Added '{clean_name}' ({v_cat}) with {v_init_stock} kg stock")
                st.success(f"Added '{clean_name}' to catalog and dataset.")
                st.rerun()

    with col_del:
        st.subheader("Delete Vegetable")
        all_vegs = sorted(set(data["Vegetable"].unique()).union({x["Vegetable"] for x in st.session_state.veg_catalog}))
        if all_vegs:
            del_target = st.selectbox(
                "Select Vegetable to Remove",
                all_vegs,
                format_func=lambda v: f"{v} ({cat_map.get(v, 'General Vegetable')})",
                key="del_veg_select",
            )
            confirm_del = st.checkbox("I confirm deleting this vegetable and its records", key="confirm_del_veg")
            if st.button("Delete Vegetable", disabled=not confirm_del, key="btn_del_veg"):
                st.session_state.veg_catalog = [x for x in st.session_state.veg_catalog if x["Vegetable"] != del_target]
                updated_df = data[data["Vegetable"] != del_target].reset_index(drop=True)
                compute_predictions.clear()
                save_data(updated_df)
                log_activity("Delete Vegetable", f"Deleted '{del_target}' ({cat_map.get(del_target, 'General Vegetable')})")
                st.success(f"Deleted '{del_target}'.")
                st.rerun()
        else:
            st.info("No vegetables available to delete.")

# ==============================================================================
# MODULE 4: INVENTORY MANAGEMENT
# ==============================================================================
elif menu == "4. Inventory Management":
    st.title("📦 Inventory Management")
    st.caption("Filter stock by status or category, edit current stock directly, or record a new weekly entry.")

    f_col1, f_col2, f_col3 = st.columns(3)
    with f_col1:
        inv_status_filter = st.selectbox("Status Filter", ["All", "RESTOCK NEEDED", "SUFFICIENT STOCK"], key="inv_status")
    with f_col2:
        inv_cat_filter = st.selectbox("Category Filter", ["All Categories"] + sorted(set(cat_map.values())), key="inv_cat")
    with f_col3:
        inv_sort_by = st.selectbox(
            "Sort By",
            ["Additional Stock Needed (kg)", "Available Stock (kg)", "Predicted Next Week (kg)", "Vegetable"],
            key="inv_sort",
        )

    filtered_inv_df = filter_and_sort_summary(summary_df, status_filter=inv_status_filter, sort_by=inv_sort_by)
    if not filtered_inv_df.empty:
        inv_table = attach_category(
            filtered_inv_df[
                ["Vegetable", "Available Stock (kg)", "Predicted Next Week (kg)", "Additional Stock Needed (kg)", "Status"]
            ],
            cat_map,
        )
        if inv_cat_filter != "All Categories":
            inv_table = inv_table[inv_table["Category"] == inv_cat_filter]
        st.dataframe(inv_table, use_container_width=True)
    else:
        st.info("No vegetables match the selected filter.")

    veg_list = sorted(data["Vegetable"].unique())
    if veg_list:
        col_edit, col_week = st.columns(2)

        with col_edit:
            st.subheader("Direct Stock Edit")
            default_idx = veg_list.index("Bell Pepper") if "Bell Pepper" in veg_list else 0
            edit_veg = st.selectbox(
                "Vegetable",
                veg_list,
                index=default_idx,
                format_func=lambda v: f"{v} ({cat_map.get(v, 'General Vegetable')})",
                key="direct_edit_veg",
            )
            current_stock_val = float(data[data["Vegetable"] == edit_veg].sort_values("Week").iloc[-1]["Stock_kg"])
            new_stock_val = st.number_input("New Stock (kg)", min_value=0.0, value=current_stock_val, step=1.0, key="new_stock_input")
            if st.button("Update Stock Now", type="primary", key="btn_update_stock"):
                idx_to_update = data[data["Vegetable"] == edit_veg].sort_values("Week").index[-1]
                updated = data.copy()
                updated.loc[idx_to_update, "Stock_kg"] = round(float(new_stock_val), 2)
                compute_predictions.clear()
                save_data(updated)
                log_activity(
                    "Direct Stock Edit",
                    f"Updated {edit_veg} ({cat_map.get(edit_veg, 'General Vegetable')}) stock to {new_stock_val:.2f} kg",
                )
                st.success(f"Updated {edit_veg} stock to {new_stock_val:.2f} kg.")
                st.rerun()

        with col_week:
            st.subheader("Add Weekly Sales & Stock Record")
            with st.form("add_weekly_record_form"):
                sel_v = st.selectbox(
                    "Select Vegetable",
                    veg_list,
                    format_func=lambda v: f"{v} ({cat_map.get(v, 'General Vegetable')})",
                )
                veg_grp = data[data["Vegetable"] == sel_v].sort_values("Week")
                next_w = int(veg_grp["Week"].max()) + 1 if not veg_grp.empty else 1
                last_s = float(veg_grp.iloc[-1]["Sales_kg"]) if not veg_grp.empty else 0.0
                last_st = float(veg_grp.iloc[-1]["Stock_kg"]) if not veg_grp.empty else 0.0

                wk_num = st.number_input("Week Number", min_value=1, value=next_w, step=1)
                wk_sales = st.number_input("Sales (kg)", min_value=0.0, value=last_s, step=5.0)
                wk_stock = st.number_input("Ending Stock (kg)", min_value=0.0, value=last_st, step=5.0)
                wk_sub = st.form_submit_button("Save Weekly Entry")

            if wk_sub:
                new_rec = pd.DataFrame(
                    [
                        {
                            "Vegetable": sel_v,
                            "Week": int(wk_num),
                            "Sales_kg": float(wk_sales),
                            "Stock_kg": float(wk_stock),
                            "Prev_Sales_kg": float(last_s),
                        }
                    ]
                )
                compute_predictions.clear()
                save_data(pd.concat([data, new_rec], ignore_index=True))
                log_activity(
                    "Add Weekly Record",
                    f"{sel_v} ({cat_map.get(sel_v, 'General Vegetable')}) W{int(wk_num)}: Sales={wk_sales} kg, Stock={wk_stock} kg",
                )
                st.success(f"Saved Week {int(wk_num)} record for {sel_v}.")
                st.rerun()

# ==============================================================================
# MODULE 5: HISTORICAL SALES
# ==============================================================================
elif menu == "5. Historical Sales":
    st.title("📜 Historical Sales")
    st.caption("Inspect historical weekly and monthly sales by category or import a custom CSV dataset.")

    with st.expander("Import Custom CSV Dataset"):
        hist_csv = st.file_uploader("Upload CSV (Vegetable, Week, Sales_kg, Stock_kg, Prev_Sales_kg)", type=["csv"], key="hist_csv_up")
        if hist_csv is not None:
            imported_df = normalize_df(pd.read_csv(hist_csv))
            if not imported_df.empty:
                compute_predictions.clear()
                save_data(imported_df)
                log_activity("Import CSV", f"Loaded {len(imported_df):,} rows from {hist_csv.name}")
                st.success(f"Imported {len(imported_df):,} rows.")
                st.rerun()

    hist_with_cat = attach_category(data, cat_map)
    cat_choices = ["All Categories"] + sorted(hist_with_cat["Category"].unique())
    sel_hist_cat = st.selectbox("Category", cat_choices, key="hist_cat_filter")
    if sel_hist_cat != "All Categories":
        hist_with_cat = hist_with_cat[hist_with_cat["Category"] == sel_hist_cat]

    tab_wk, tab_mo = st.tabs(["Weekly History", "Monthly Rollup (4-Week Blocks)"])
    with tab_wk:
        st.dataframe(hist_with_cat.tail(500), use_container_width=True)
    with tab_mo:
        mo_df = hist_with_cat.copy()
        mo_df["Month_Block"] = ((mo_df["Week"] - 1) // 4) + 1
        mo_summary = (
            mo_df.groupby(["Vegetable", "Category", "Month_Block"], as_index=False)[["Sales_kg", "Stock_kg"]]
            .agg({"Sales_kg": "sum", "Stock_kg": "mean"})
            .round(2)
        )
        st.dataframe(mo_summary.tail(500), use_container_width=True)

# ==============================================================================
# MODULE 6: WEEKLY PREDICTIONS
# ==============================================================================
elif menu == "6. Weekly Predictions":
    st.title("📈 Weekly Demand Predictions")
    st.caption("Next-week demand forecast per vegetable and category compared against last week's sales.")

    if not summary_df.empty:
        wk_df = attach_category(
            summary_df[
                ["Vegetable", "Latest Week", "Last Week Sales (kg)", "Predicted Next Week (kg)", "Vs Last Week (kg)", "Available Stock (kg)"]
            ],
            cat_map,
        )
        sel_wk_cat = st.selectbox("Filter by Category", ["All Categories"] + sorted(wk_df["Category"].unique()), key="wk_cat")
        if sel_wk_cat != "All Categories":
            wk_df = wk_df[wk_df["Category"] == sel_wk_cat]

        st.dataframe(wk_df, use_container_width=True)

        fig, ax = plt.subplots(figsize=(10, 4.5))
        fig.patch.set_facecolor(palette["plot_bg"])
        ax.set_facecolor(palette["plot_bg"])

        labels = [f"{r['Vegetable']} ({r['Category'][:6]})" for _, r in wk_df.iterrows()]
        x_idx = np.arange(len(labels))
        ax.plot(x_idx, wk_df["Last Week Sales (kg)"], marker="o", label="Last Week Sales (kg)")
        ax.plot(x_idx, wk_df["Predicted Next Week (kg)"], marker="s", label="Predicted Next Week (kg)")

        ax.set_xticks(x_idx)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8, color=palette["text"])
        ax.tick_params(colors=palette["text"])
        ax.set_ylabel("Kilograms (kg)", color=palette["text"])
        ax.set_title("Last Week Sales vs. Predicted Next Week Demand", color=palette["text"])
        ax.grid(True, linestyle="--", alpha=0.4, color=palette["grid"])
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("No prediction data available.")

# ==============================================================================
# MODULE 7: MONTHLY PREDICTIONS
# ==============================================================================
elif menu == "7. Monthly Predictions":
    st.title("🗓️ Monthly Demand Predictions (4-Week Forecast)")
    st.caption("Projected 4-week demand per vegetable and category.")

    if not summary_df.empty:
        mo_pred_df = attach_category(
            summary_df[["Vegetable", "Predicted Next Week (kg)", "Predicted Next Month (4W kg)", "Available Stock (kg)"]],
            cat_map,
        )
        sel_mo_cat = st.selectbox("Filter by Category", ["All Categories"] + sorted(mo_pred_df["Category"].unique()), key="mo_cat")
        if sel_mo_cat != "All Categories":
            mo_pred_df = mo_pred_df[mo_pred_df["Category"] == sel_mo_cat]

        st.dataframe(mo_pred_df, use_container_width=True)

        fig, ax = plt.subplots(figsize=(10, 4.5))
        fig.patch.set_facecolor(palette["plot_bg"])
        ax.set_facecolor(palette["plot_bg"])

        labels = [f"{r['Vegetable']} ({r['Category'][:6]})" for _, r in mo_pred_df.iterrows()]
        x_idx = np.arange(len(labels))
        ax.bar(x_idx, mo_pred_df["Predicted Next Month (4W kg)"], color=palette["accent"])
        ax.set_xticks(x_idx)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8, color=palette["text"])
        ax.tick_params(colors=palette["text"])
        ax.set_ylabel("Projected 4-Week Demand (kg)", color=palette["text"])
        ax.set_title("4-Week Monthly Demand Forecast", color=palette["text"])
        ax.grid(True, axis="y", linestyle="--", alpha=0.4, color=palette["grid"])
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("No monthly forecast data available.")

# ==============================================================================
# MODULE 8: STOCK SHORTAGE
# ==============================================================================
elif menu == "8. Stock Shortage":
    st.title("⚠️ Stock Shortage & Restock Alerts")
    st.caption("Identify vegetables by category that need restocking based on next-week forecast plus reorder buffer.")

    if not summary_df.empty:
        short_base = attach_category(summary_df, cat_map)
        s_col1, s_col2 = st.columns(2)
        with s_col1:
            short_status = st.selectbox("Alert Filter", ["All", "RESTOCK NEEDED", "SUFFICIENT STOCK"], key="short_status")
        with s_col2:
            short_cat = st.selectbox("Category Filter", ["All Categories"] + sorted(short_base["Category"].unique()), key="short_cat")

        view_short = short_base.copy()
        if short_status != "All":
            view_short = view_short[view_short["Status"] == short_status]
        if short_cat != "All Categories":
            view_short = view_short[view_short["Category"] == short_cat]

        view_short = view_short.sort_values("Additional Stock Needed (kg)", ascending=False).reset_index(drop=True)

        for _, r in view_short.iterrows():
            if r["Status"] == "RESTOCK NEEDED":
                st.error(
                    f"**{r['Vegetable']} ({r['Category']}) — RESTOCK NEEDED**: "
                    f"Available {r['Available Stock (kg)']} kg vs. Needed {r['Predicted Next Week (kg)']} kg forecast + "
                    f"{r['Reorder Buffer (kg)']} kg buffer → **Order +{r['Additional Stock Needed (kg)']} kg**"
                )
            else:
                st.success(
                    f"**{r['Vegetable']} ({r['Category']}) — SUFFICIENT STOCK**: "
                    f"Available {r['Available Stock (kg)']} kg"
                )

        st.dataframe(
            view_short[
                [
                    "Vegetable",
                    "Category",
                    "Available Stock (kg)",
                    "Predicted Next Week (kg)",
                    "Reorder Buffer (kg)",
                    "Additional Stock Needed (kg)",
                    "Status",
                ]
            ],
            use_container_width=True,
        )
    else:
        st.info("No stock data available.")

# ==============================================================================
# MODULE 9: ANALYTICS & REPORTS
# ==============================================================================
elif menu == "9. Analytics & Reports":
    st.title("📉 Analytics, Model Evaluation & Reports")
    st.caption("Review Multiple Linear Regression accuracy metrics, dataset controls, scatter plots, and CSV exports.")

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("MAE (Mean Absolute Error)", f"{pred_bundle['mae']:.2f} kg", "Lower is better")
    with m2:
        render_kpi_card("RMSE (Root Mean Sq. Error)", f"{pred_bundle['rmse']:.2f} kg", "Penalizes large errors")
    with m3:
        render_kpi_card("R² Score", f"{pred_bundle['r2']:.4f}", "Closer to 1.00 is better")
    with m4:
        render_kpi_card("Dataset Rows", f"{len(data):,}", f"{data['Vegetable'].nunique()} vegetables")

    st.markdown(f"**Current Dataset Size:** {len(data):,} rows across {data['Vegetable'].nunique()} vegetables | **Storage Mode:** {st.session_state.storage_mode}")

    act_col1, act_col2, act_col3 = st.columns(3)
    with act_col1:
        if st.button("Generate Fresh 100,000-Row Dataset", type="primary", use_container_width=True, key="btn_gen_100k"):
            fresh_df = generate_hundred_thousand_rows_df(seed=42, n_weeks=5000)
            compute_predictions.clear()
            save_data(fresh_df)
            log_activity("Generate 100k Dataset", f"Generated {len(fresh_df):,} rows (20 vegetables x 5,000 weeks)")
            st.success(f"Generated {len(fresh_df):,} rows of vegetable inventory & demand data.")
            st.rerun()

    with act_col2:
        if st.button("Reset to Default 100k Dataset", use_container_width=True, key="btn_reset_100k"):
            default_df = generate_hundred_thousand_rows_df(seed=42, n_weeks=5000)
            st.session_state.veg_catalog = [item.copy() for item in VEGETABLE_CATALOG_20]
            compute_predictions.clear()
            save_data(default_df)
            log_activity("Reset Default Dataset", f"Restored {len(default_df):,} rows and 20-item catalog")
            st.success(f"Reset complete: {len(default_df):,} rows loaded.")
            st.rerun()

    with act_col3:
        uploaded_csv = st.file_uploader("Upload Custom CSV", type=["csv"], key="analytics_csv_uploader")
        if uploaded_csv is not None:
            custom_df = normalize_df(pd.read_csv(uploaded_csv))
            if not custom_df.empty:
                compute_predictions.clear()
                save_data(custom_df)
                log_activity("Upload Custom CSV", f"Loaded {len(custom_df):,} rows from {uploaded_csv.name}")
                st.success(f"Loaded {len(custom_df):,} rows.")
                st.rerun()

    st.subheader("Actual Sales vs. Previous Week Sales Scatter Plot")
    sc_col1, sc_col2 = st.columns([2, 2])
    with sc_col1:
        sc_veg = st.selectbox("Vegetable Filter", ["All Vegetables"] + sorted(data["Vegetable"].unique()), key="sc_veg_sel")
    with sc_col2:
        max_pts = min(5000, len(data)) if len(data) > 0 else 100
        sample_limit = st.slider("Max Points to Plot", min_value=100, max_value=max(100, max_pts), value=min(1500, max(100, max_pts)), step=100)

    plot_df = data if sc_veg == "All Vegetables" else data[data["Vegetable"] == sc_veg]
    if len(plot_df) > sample_limit:
        plot_df = plot_df.sample(n=sample_limit, random_state=42)

    if not plot_df.empty:
        fig, ax = plt.subplots(figsize=(9, 4))
        fig.patch.set_facecolor(palette["plot_bg"])
        ax.set_facecolor(palette["plot_bg"])
        ax.scatter(plot_df["Prev_Sales_kg"], plot_df["Sales_kg"], alpha=0.5, s=16)
        ax.set_xlabel("Previous Week Sales (kg)", color=palette["text"])
        ax.set_ylabel("Actual Sales (kg)", color=palette["text"])
        ax.set_title(f"Sales vs. Previous Week Sales ({sc_veg})", color=palette["text"])
        ax.tick_params(colors=palette["text"])
        ax.grid(True, linestyle="--", alpha=0.35, color=palette["grid"])
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Export Forecast & Shortage Report")
    export_df = attach_category(summary_df, cat_map)
    csv_bytes = export_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Summary Report (CSV)",
        data=csv_bytes,
        file_name=f"vegetable_forecast_report_{int(time.time())}.csv",
        mime="text/csv",
        use_container_width=True,
    )
