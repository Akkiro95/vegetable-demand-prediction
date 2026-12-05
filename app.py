import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import streamlit as st

st.set_page_config(
    page_title="Vegetable Inventory Stock Management & Demand Prediction",
    layout="wide",
)

CSV_FILE = "vegetable_data.csv"

VEGETABLE_CATALOG_20 = [
    {"Vegetable": "Carrots", "Category": "Root Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 60.0},
    {"Vegetable": "Potato", "Category": "Root Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 150.0},
    {"Vegetable": "Onion", "Category": "Bulb Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 110.0},
    {"Vegetable": "Garlic", "Category": "Bulb Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 50.0},
    {"Vegetable": "Radish", "Category": "Root Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 40.0},
    {"Vegetable": "Ginger", "Category": "Rhizome Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 35.0},
    {"Vegetable": "Cabbage", "Category": "Leafy Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 50.0},
    {"Vegetable": "Pechay", "Category": "Leafy Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 70.0},
    {"Vegetable": "Spinach", "Category": "Leafy Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 40.0},
    {"Vegetable": "Lettuce", "Category": "Leafy Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 35.0},
    {"Vegetable": "Malunggay", "Category": "Leafy Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 50.0},
    {"Vegetable": "Kangkong", "Category": "Leafy Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 75.0},
    {"Vegetable": "Eggplant", "Category": "Fruit Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 45.0},
    {"Vegetable": "Tomato", "Category": "Fruit Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 100.0},
    {"Vegetable": "Cucumber", "Category": "Fruit Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 60.0},
    {"Vegetable": "Squash", "Category": "Gourd / Squash", "Unit": "kg", "Reorder Threshold (kg)": 95.0},
    {"Vegetable": "Bitter Gourd", "Category": "Gourd / Squash", "Unit": "kg", "Reorder Threshold (kg)": 45.0},
    {"Vegetable": "Okra", "Category": "Pod Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 40.0},
    {"Vegetable": "Bell Pepper", "Category": "Fruit Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 50.0},
    {"Vegetable": "String Beans", "Category": "Legume / Bean", "Unit": "kg", "Reorder Threshold (kg)": 65.0},
    {"Vegetable": "Chayote", "Category": "Gourd / Squash", "Unit": "kg", "Reorder Threshold (kg)": 55.0},
    {"Vegetable": "Sweet Potato", "Category": "Root Vegetable", "Unit": "kg", "Reorder Threshold (kg)": 80.0},
]

# --- SESSION STATE ---
if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "Light"
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "current_user" not in st.session_state:
    st.session_state.current_user = None
if "users" not in st.session_state:
    st.session_state.users = [
        {"Username": "admin", "Password": "123", "Full Name": "System Administrator", "Role": "Admin", "Status": "Active"},
        {"Username": "staff", "Password": "123", "Full Name": "Inventory Staff", "Role": "Staff", "Status": "Active"},
    ]
if "veg_catalog" not in st.session_state:
    st.session_state.veg_catalog = list(VEGETABLE_CATALOG_20)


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
    """Generate 100,000 rows (20 vegetables x 5,000 weeks) fast using NumPy."""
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
    if "Week" not in out.columns:
        out["Week"] = 1
    if "Sales_kg" not in out.columns:
        out["Sales_kg"] = 0.0
    if "Stock_kg" not in out.columns:
        out["Stock_kg"] = 0.0
    if "Prev_Sales_kg" not in out.columns:
        out["Prev_Sales_kg"] = out["Sales_kg"]

    out["Vegetable"] = out["Vegetable"].astype(str).str.strip()
    out["Week"] = pd.to_numeric(out["Week"], errors="coerce").fillna(1).astype(int)
    out["Sales_kg"] = pd.to_numeric(out["Sales_kg"], errors="coerce").fillna(0.0)
    out["Stock_kg"] = pd.to_numeric(out["Stock_kg"], errors="coerce").fillna(0.0)
    out["Prev_Sales_kg"] = pd.to_numeric(out["Prev_Sales_kg"], errors="coerce").fillna(out["Sales_kg"])
    return out


def load_data() -> pd.DataFrame:
    if "veg_df" in st.session_state and not st.session_state.veg_df.empty:
        return normalize_df(st.session_state.veg_df)

    if not os.path.exists(CSV_FILE):
        df = generate_hundred_thousand_rows_df(seed=42, n_weeks=5000)
        try:
            df.to_csv(CSV_FILE, index=False)
        except PermissionError:
            pass
        st.session_state.veg_df = df
        return df

    df = normalize_df(pd.read_csv(CSV_FILE))
    st.session_state.veg_df = df
    return df


def save_data(df: pd.DataFrame) -> None:
    clean_df = normalize_df(df)
    st.session_state.veg_df = clean_df
    try:
        clean_df.to_csv(CSV_FILE, index=False)
    except PermissionError:
        st.warning("Could not overwrite vegetable_data.csv (close Excel if open). Updated in active session.")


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


@st.cache_data(show_spinner=False)
def compute_predictions(df: pd.DataFrame) -> pd.DataFrame:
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

        diff_vs_last = pred_next_week - last_week_sales
        pct_vs_last = (diff_vs_last / last_week_sales * 100.0) if last_week_sales != 0 else 0.0
        last_4_weeks_sales = float(vdf.tail(4)["Sales_kg"].sum())
        diff_month = pred_next_month - last_4_weeks_sales
        shortage = max(0.0, pred_next_week - avail_stock)
        status = "RESTOCK NEEDED" if shortage > 0 else "SUFFICIENT STOCK"

        rows.append(
            {
                "Vegetable": veg,
                "Last Week": last_week,
                "Last Week Sales (kg)": round(last_week_sales, 2),
                "Next Week": next_week,
                "Predicted Next Week (kg)": round(pred_next_week, 2),
                "Vs Last Week (kg)": round(diff_vs_last, 2),
                "Vs Last Week (%)": round(pct_vs_last, 1),
                "Last 4 Weeks Sales (kg)": round(last_4_weeks_sales, 2),
                "Predicted Next Month (kg)": round(pred_next_month, 2),
                "Vs Prev Month (kg)": round(diff_month, 2),
                "Available Stock (kg)": round(avail_stock, 2),
                "Additional Stock Needed (kg)": round(shortage, 2),
                "Status": status,
            }
        )
    return pd.DataFrame(rows)


# =========================================================
# 1. LOGIN & REGISTRATION PAGE
# =========================================================
if not st.session_state.logged_in:
    _, right_col = st.columns([8.5, 1.5])
    with right_col:
        render_theme_switcher("login")

    render_banner(
        "Vegetable Inventory Stock Management & Demand Prediction System",
        "Sign in or register an account to access inventory tracking, demand forecasting, and shortage alerts.",
    )

    tab_login, tab_reg = st.tabs(["Login", "Registration"])

    with tab_login:
        with st.form("login_form"):
            username = st.text_input("Username", placeholder="Enter username (e.g. admin or staff)")
            password = st.text_input("Password", type="password", placeholder="Enter password (e.g. 123)")
            submitted = st.form_submit_button("Login", type="primary")
            if submitted:
                matched = next(
                    (u for u in st.session_state.users if u["Username"] == username and u["Password"] == password),
                    None,
                )
                if matched:
                    st.session_state.logged_in = True
                    st.session_state.current_user = matched
                    st.rerun()
                else:
                    st.error("Invalid username or password. Default accounts: admin / 123 or staff / 123.")

    with tab_reg:
        with st.form("register_form"):
            new_fullname = st.text_input("Full Name")
            new_username = st.text_input("New Username")
            new_password = st.text_input("New Password", type="password")
            new_role = st.selectbox("Role", ["Staff", "Admin"])
            reg_submitted = st.form_submit_button("Register Account", type="primary")
            if reg_submitted:
                if not new_fullname or not new_username or not new_password:
                    st.warning("Please complete all required fields.")
                elif any(u["Username"] == new_username for u in st.session_state.users):
                    st.error("That username is already taken.")
                else:
                    st.session_state.users.append(
                        {
                            "Username": new_username,
                            "Password": new_password,
                            "Full Name": new_fullname,
                            "Role": new_role,
                            "Status": "Active",
                        }
                    )
                    st.success("Account created successfully! You can now log in.")
    st.stop()


# =========================================================
# SIDEBAR NAVIGATION (LOGGED IN)
# =========================================================
data = load_data()
summary_df = compute_predictions(data)
user = st.session_state.current_user

st.sidebar.markdown("### Navigation Menu")
st.sidebar.markdown(f"**Signed in as:** {user['Full Name']}  \n**Role:** `{user['Role']}`")
render_theme_switcher("sidebar")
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
        st.session_state.logged_in = False
        st.session_state.current_user = None
        st.rerun()


# =========================================================
# 1. DASHBOARD
# =========================================================
elif menu == "1. Dashboard":
    render_banner(
        "Dashboard Overview",
        "Real-time snapshot of vegetable stock levels, next-week demand predictions, and restock alerts.",
    )
    total_vegs = int(summary_df["Vegetable"].nunique())
    total_stock = float(summary_df["Available Stock (kg)"].sum())
    total_pred_week = float(summary_df["Predicted Next Week (kg)"].sum())
    shortage_count = int((summary_df["Status"] == "RESTOCK NEEDED").sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Vegetables", f"{total_vegs} kg")
    c2.metric("Total Available Stock", f"{total_stock:.2f} kg")
    c3.metric("Predicted Demand (Next Week)", f"{total_pred_week:.2f} kg")
    c4.metric("Items Needing Restock", f"{shortage_count} kg")

    st.subheader("Inventory & Forecast Summary")
    st.dataframe(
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
        use_container_width=True,
    )


# =========================================================
# 2. USER MANAGEMENT
# =========================================================
elif menu == "2. User Management":
    render_banner("User Management", "View system users, roles, and account status.")

    users_display = pd.DataFrame(st.session_state.users)[["Username", "Full Name", "Role", "Status"]]
    st.dataframe(users_display, use_container_width=True)

    if user["Role"] == "Admin":
        st.subheader("Add New User")
        with st.form("add_user_form"):
            u_name = st.text_input("Username")
            f_name = st.text_input("Full Name")
            u_pass = st.text_input("Password", type="password")
            u_role = st.selectbox("Role", ["Staff", "Admin"])
            if st.form_submit_button("Add User", type="primary"):
                if u_name and f_name and u_pass:
                    if any(u["Username"] == u_name for u in st.session_state.users):
                        st.error("Username already exists.")
                    else:
                        st.session_state.users.append(
                            {
                                "Username": u_name,
                                "Password": u_pass,
                                "Full Name": f_name,
                                "Role": u_role,
                                "Status": "Active",
                            }
                        )
                        st.success(f"User '{f_name}' added successfully.")
                        st.rerun()
                else:
                    st.warning("Please fill in all fields.")
    else:
        st.info("You are logged in as Staff. Only Admin users can add new accounts.")


# =========================================================
# 3. VEGETABLE MANAGEMENT
# =========================================================
elif menu == "3. Vegetable Management":
    render_banner("Vegetable Management", "Manage tracked vegetables and reorder thresholds.")

    existing_cat_names = {item["Vegetable"] for item in st.session_state.veg_catalog}
    for v in sorted(data["Vegetable"].dropna().unique()):
        if v not in existing_cat_names:
            st.session_state.veg_catalog.append(
                {
                    "Vegetable": v,
                    "Category": "General Vegetable",
                    "Unit": "kg",
                    "Reorder Threshold (kg)": 50.0,
                }
            )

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
                            "Reorder Threshold (kg)": v_thresh,
                        }
                    )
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
                    save_data(data)
                st.success(f"Vegetable '{clean_name}' saved.")
                st.rerun()
            else:
                st.warning("Please enter a vegetable name.")


# =========================================================
# 4. INVENTORY MANAGEMENT
# =========================================================
elif menu == "4. Inventory Management":
    render_banner("Inventory Management", "Monitor stock availability and append weekly sales and stock records.")

    st.dataframe(
        summary_df[["Vegetable", "Available Stock (kg)", "Predicted Next Week (kg)", "Additional Stock Needed (kg)", "Status"]],
        use_container_width=True,
    )

    st.subheader("Add Weekly Sales & Stock Record")
    with st.form("inventory_update_form"):
        veg_list = sorted(data["Vegetable"].dropna().unique())
        sel_v = st.selectbox("Select Vegetable", veg_list)
        next_wk_default = int(data[data["Vegetable"] == sel_v]["Week"].max()) + 1
        wk_num = st.number_input("Week Number", min_value=1, value=next_wk_default, step=1)
        s_kg = st.number_input("Sales (kg)", min_value=0.0, max_value=1000.0, value=50.0)
        st_kg = st.number_input("Available Stock (kg)", min_value=0.0, max_value=1000.0, value=70.0)
        if st.form_submit_button("Save Record to CSV", type="primary"):
            prev_s = float(data[data["Vegetable"] == sel_v].sort_values("Week")["Sales_kg"].iloc[-1])
            new_entry = pd.DataFrame(
                [
                    {
                        "Vegetable": sel_v,
                        "Week": int(wk_num),
                        "Sales_kg": float(s_kg),
                        "Stock_kg": float(st_kg),
                        "Prev_Sales_kg": prev_s,
                    }
                ]
            )
            data = pd.concat([data, new_entry], ignore_index=True)
            save_data(data)
            st.success(f"Saved Week {wk_num} record for {sel_v}.")
            st.rerun()


# =========================================================
# 5. HISTORICAL SALES
# =========================================================
elif menu == "5. Historical Sales":
    render_banner("Historical Sales Records", "Review past weekly sales and monthly aggregated performance.")

    tab_wk, tab_mo = st.tabs(["Weekly Historical Sales", "Monthly Aggregated Sales"])

    with tab_wk:
        veg_filter = st.multiselect(
            "Filter vegetables",
            options=sorted(data["Vegetable"].unique()),
            default=sorted(data["Vegetable"].unique()),
        )
        filtered = data[data["Vegetable"].isin(veg_filter)].sort_values(["Vegetable", "Week"])
        st.dataframe(filtered.head(5000), use_container_width=True)
        if len(filtered) > 5000:
            st.caption(f"Showing first 5,000 of {len(filtered):,} matching rows for smooth table rendering.")

    with tab_mo:
        monthly_df = data.copy()
        monthly_df["Month"] = ((monthly_df["Week"] - 1) // 4) + 1
        grouped_mo = (
            monthly_df.groupby(["Vegetable", "Month"], as_index=False)
            .agg(Total_Sales_kg=("Sales_kg", "sum"), Avg_Stock_kg=("Stock_kg", "mean"))
        )
        st.dataframe(grouped_mo, use_container_width=True)


# =========================================================
# 6. WEEKLY PREDICTIONS
# =========================================================
elif menu == "6. Weekly Predictions":
    render_banner(
        "Weekly Demand Prediction",
        "Compare Next Week predicted demand against Last Week actual sales on a 0–1,000 kg scale.",
    )

    selected_veg = st.selectbox("Select Vegetable", sorted(data["Vegetable"].unique()))
    veg_data = data[data["Vegetable"] == selected_veg].sort_values("Week")
    row = summary_df[summary_df["Vegetable"] == selected_veg].iloc[0]

    last_wk = int(row["Last Week"])
    next_wk = int(row["Next Week"])
    last_sales = float(row["Last Week Sales (kg)"])
    pred_next = float(row["Predicted Next Week (kg)"])
    diff_wk = float(row["Vs Last Week (kg)"])
    pct_wk = float(row["Vs Last Week (%)"])
    avail = float(row["Available Stock (kg)"])
    shortage = float(row["Additional Stock Needed (kg)"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Available Stock", f"{avail:.2f} kg")
    c2.metric(
        f"Predicted Demand (Week {next_wk})",
        f"{pred_next:.2f} kg",
        delta=f"{diff_wk:+.2f} kg ({pct_wk:+.1f}%) vs Week {last_wk}",
    )
    c3.metric("Additional Stock Needed", f"{shortage:.2f} kg")
    c4.metric("Status", row["Status"])

    if diff_wk > 0:
        st.info(
            f"**Weekly Comparison:** Next Week (Week {next_wk}) predicted demand is **{diff_wk:.2f} kg (+{pct_wk:.1f}%) higher** "
            f"than Last Week (Week {last_wk}: **{last_sales:.2f} kg**)."
        )
    elif diff_wk < 0:
        st.info(
            f"**Weekly Comparison:** Next Week (Week {next_wk}) predicted demand is **{abs(diff_wk):.2f} kg ({pct_wk:.1f}%) lower** "
            f"than Last Week (Week {last_wk}: **{last_sales:.2f} kg**)."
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
        label=f"Predicted Demand (Week {next_wk})",
    )
    max_y = max(1000.0, float(plot_veg_df["Sales_kg"].max()), float(plot_veg_df["Stock_kg"].max()), pred_next)
    ax.set_ylim(0, max_y)
    ax.set_xlabel("Week Number")
    ax.set_ylabel("Quantity (kg)")
    ax.set_title(f"{selected_veg} — Weekly Sales & Next Week Prediction (0–1,000 kg)")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig)

    st.subheader("All Vegetables Weekly Comparison")
    st.dataframe(
        summary_df[
            [
                "Vegetable",
                "Last Week",
                "Last Week Sales (kg)",
                "Next Week",
                "Predicted Next Week (kg)",
                "Vs Last Week (kg)",
                "Vs Last Week (%)",
            ]
        ],
        use_container_width=True,
    )


# =========================================================
# 7. MONTHLY PREDICTIONS
# =========================================================
elif menu == "7. Monthly Predictions":
    render_banner(
        "Monthly Demand Prediction",
        "4-week demand projection for the upcoming month compared with the previous 4 weeks.",
    )

    st.dataframe(
        summary_df[
            [
                "Vegetable",
                "Last 4 Weeks Sales (kg)",
                "Predicted Next Month (kg)",
                "Vs Prev Month (kg)",
                "Available Stock (kg)",
            ]
        ],
        use_container_width=True,
    )

    plt.style.use(mpl_style)
    fig, ax = plt.subplots(figsize=(10, 4))
    x_idx = np.arange(len(summary_df))
    width = 0.35
    ax.bar(x_idx - width / 2, summary_df["Last 4 Weeks Sales (kg)"], width, color="#94a3b8", label="Previous Month (4 Weeks)")
    ax.bar(x_idx + width / 2, summary_df["Predicted Next Month (kg)"], width, color="#16a34a", label="Predicted Next Month (4 Weeks)")
    max_y_m = max(1000.0, float(summary_df["Last 4 Weeks Sales (kg)"].max()), float(summary_df["Predicted Next Month (kg)"].max()))
    ax.set_ylim(0, max_y_m)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(summary_df["Vegetable"], rotation=35, ha="right")
    ax.set_ylabel("Quantity (kg)")
    ax.set_title("Monthly Demand Comparison (0–1,000 kg)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig)


# =========================================================
# 8. STOCK SHORTAGE
# =========================================================
elif menu == "8. Stock Shortage":
    render_banner(
        "Stock Shortage Prediction",
        "Identify RESTOCK NEEDED vs. SUFFICIENT STOCK and exact additional kilograms required.",
    )

    for _, r in summary_df.iterrows():
        if r["Status"] == "RESTOCK NEEDED":
            st.error(
                f"**{r['Vegetable']} — RESTOCK NEEDED** | Available Stock: {r['Available Stock (kg)']:.2f} kg | "
                f"Predicted Demand: {r['Predicted Next Week (kg)']:.2f} kg | "
                f"Additional Stock Needed: **{r['Additional Stock Needed (kg)']:.2f} kg**"
            )
        else:
            st.success(
                f"**{r['Vegetable']} — SUFFICIENT STOCK** | Available Stock: {r['Available Stock (kg)']:.2f} kg | "
                f"Predicted Demand: {r['Predicted Next Week (kg)']:.2f} kg | Additional Stock Needed: 0.00 kg"
            )

    st.dataframe(
        summary_df[["Vegetable", "Available Stock (kg)", "Predicted Next Week (kg)", "Additional Stock Needed (kg)", "Status"]],
        use_container_width=True,
    )


# =========================================================
# 9. ANALYTICS & REPORTS
# =========================================================
elif menu == "9. Analytics & Reports":
    render_banner(
        "Analytics & Reports",
        "Multiple linear regression scatter plots (0–1,000 kg), 100,000-row dataset generator, and CSV export.",
    )

    if st.button("Generate Fresh 100,000-Row Dataset (20 Vegetables x 5,000 Weeks)", type="primary"):
        fresh_df = generate_hundred_thousand_rows_df(seed=42, n_weeks=5000)
        save_data(fresh_df)
        st.success(f"Generated {len(fresh_df):,} rows of vegetable inventory & demand data.")
        st.rerun()

    st.caption(f"Current dataset size: {len(data):,} rows across {data['Vegetable'].nunique()} vegetables.")

    features = ["Week", "Stock_kg", "Prev_Sales_kg"]
    X_reg = data[features]
    y_reg = data["Sales_kg"]
    reg_model = LinearRegression()
    reg_model.fit(X_reg, y_reg)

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
    st.dataframe(summary_df, use_container_width=True)
    csv_report = summary_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Summary Report (CSV)",
        data=csv_report,
        file_name="vegetable_prediction_report.csv",
        mime="text/csv",
        type="primary",
    )
