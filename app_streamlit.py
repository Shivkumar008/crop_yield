import json
import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Crop Yield Predictor",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
    <style>
        .block-container { padding-top: 2rem; padding-bottom: 2rem; }
        h1 { font-weight: 600; letter-spacing: -0.5px; }
        h2, h3 { font-weight: 500; }
        [data-testid="stMetricValue"] { font-size: 1.8rem; font-weight: 600; }
        #MainMenu, footer { visibility: hidden; }
    </style>
""", unsafe_allow_html=True)

DATA_PATH = "data/crop_yield.csv"
MODEL_PATH = "models/crop_yield_model.pkl"
GEN_METRICS_PATH = "models/generalization_metrics.json"
GEN_PLOT_PATH = "models/generalization_comparison.png"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    for col in ["Crop", "Season", "State"]:
        df[col] = df[col].astype(str).str.strip()
    return df


@st.cache_data
def load_generalization_metrics():
    if os.path.exists(GEN_METRICS_PATH):
        with open(GEN_METRICS_PATH, "r") as f:
            return json.load(f)
    return None


model = load_model()
df = load_data()
gen_metrics = load_generalization_metrics()

# --- SIDEBAR: CASCADING INPUTS ---
with st.sidebar:
    st.markdown("### Field Parameters")
    st.caption("Only valid state, season, and crop combinations are shown.")

    state = st.selectbox("State", sorted(df["State"].unique()))

    # Filter seasons available in the selected state
    state_df = df[df["State"] == state]
    season = st.selectbox("Season", sorted(state_df["Season"].unique()))

    # Filter crops available in the selected state & season
    state_season_df = state_df[state_df["Season"] == season]
    crop = st.selectbox("Crop", sorted(state_season_df["Crop"].unique()))

    st.divider()

    # Use realistic defaults from the selected state & crop
    crop_subset = state_season_df[state_season_df["Crop"] == crop]
    default_rain = float(round(crop_subset["Annual_Rainfall"].median(), 1))
    default_area = float(round(crop_subset["Area"].median(), 1))
    default_fert = float(round(crop_subset["Fertilizer"].median(), 1))
    default_pest = float(round(crop_subset["Pesticide"].median(), 1))

    crop_year = st.number_input("Year", min_value=1997, max_value=2030, value=2020)
    area = st.number_input("Area (Hectares)", min_value=1.0, value=max(1.0, default_area), step=100.0)
    rainfall = st.number_input("Annual Rainfall (mm)", min_value=0.0, max_value=5000.0, value=default_rain, step=50.0)
    fertilizer = st.number_input("Fertilizer (kg)", min_value=0.0, value=default_fert, step=10000.0)
    pesticide = st.number_input("Pesticide (kg)", min_value=0.0, value=default_pest, step=50.0)

# --- MAIN HEADER ---
st.title("Crop Yield Prediction & Optimization")
st.caption("Indian Agricultural Data (1997–2020)  •  Random Forest & Generalization Analysis")

tab1, tab2, tab3 = st.tabs(["Prediction", "Generalization", "Dataset"])

# --- TAB 1: PREDICTION ---
with tab1:
    input_df = pd.DataFrame([{
        "Crop": crop,
        "Season": season,
        "State": state,
        "Crop_Year": crop_year,
        "Area": area,
        "Annual_Rainfall": rainfall,
        "Fertilizer": fertilizer,
        "Pesticide": pesticide,
    }])

    predicted_yield = model.predict(input_df)[0]
    hist_avg = crop_subset["Yield"].mean()
    pct_diff = ((predicted_yield - hist_avg) / hist_avg * 100) if hist_avg > 0 else 0.0

    # Top KPI Row
    col1, col2, col3 = st.columns(3)
    with col1:
        with st.container(border=True):
            st.metric("Predicted Yield", f"{predicted_yield:.2f}", delta=f"{pct_diff:+.1f}% vs avg")
    with col2:
        with st.container(border=True):
            st.metric(f"{state} Historical Avg", f"{hist_avg:.2f}", help="Average yield for this crop & season")
    with col3:
        with st.container(border=True):
            st.metric("Selected Region", state, delta=f"{season} • {crop_year}", delta_color="off")

    st.write("")

    # Fair Crop Optimization Card (Ranked by % Performance vs. Historical Avg)
    with st.container(border=True):
        st.markdown(f"#### Best Performing Crops for {state} ({season})")
        st.caption(
            "Ranked by **% above or below each crop's normal average** under your current rainfall & inputs "
            "(avoids bias toward heavy crops like Sugarcane)."
        )

        candidate_crops = sorted(state_season_df["Crop"].unique())

        if len(candidate_crops) > 1:
            opt_rows = []
            for c in candidate_crops:
                c_hist = state_season_df[state_season_df["Crop"] == c]["Yield"].mean()
                if c_hist <= 0:
                    continue
                pred_val = model.predict(pd.DataFrame([{
                    "Crop": c,
                    "Season": season,
                    "State": state,
                    "Crop_Year": crop_year,
                    "Area": area,
                    "Annual_Rainfall": rainfall,
                    "Fertilizer": fertilizer,
                    "Pesticide": pesticide,
                }]))[0]
                perf_pct = ((pred_val - c_hist) / c_hist) * 100
                opt_rows.append({
                    "Crop": c,
                    "Predicted Yield": round(pred_val, 2),
                    "Historical Avg": round(c_hist, 2),
                    "Performance vs Avg (%)": round(perf_pct, 1),
                })

            if opt_rows:
                opt_df = pd.DataFrame(opt_rows).sort_values(
                    by="Performance vs Avg (%)", ascending=False
                ).head(6)

                st.bar_chart(opt_df.set_index("Crop")["Performance vs Avg (%)"], height=260)
                st.dataframe(opt_df, use_container_width=True, hide_index=True)
        else:
            st.info(f"Only {crop} is recorded for {state} in the {season} season.")

# --- TAB 2: GENERALIZATION ---
with tab2:
    st.markdown("#### Does the model still work on unseen years and unseen states?")
    st.caption("Comparing 4 regression models across three real-world testing conditions.")

    if gen_metrics:
        split_choice = st.segmented_control(
            "Select Test Condition",
            options=list(gen_metrics.keys()),
            default="Random Split",
        )

        if split_choice:
            with st.container(border=True):
                st.dataframe(
                    pd.DataFrame(gen_metrics[split_choice]).T,
                    use_container_width=True,
                )

        if os.path.exists(GEN_PLOT_PATH):
            with st.container(border=True):
                st.image(GEN_PLOT_PATH, use_container_width=True)

        st.info(
            "**Takeaway:** Random Forest performs accurately on familiar states and future years (R² > 0.97), "
            "but error increases ~3.5× on completely unseen states—proving that local regional data is essential."
        )
    else:
        st.warning("Run `python3 evaluate_generalization.py` to generate generalization metrics.")

# --- TAB 3: DATASET ---
with tab3:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records", f"{len(df):,}")
    c2.metric("States", df["State"].nunique())
    c3.metric("Crops", df["Crop"].nunique())
    c4.metric("Years", f"{df['Crop_Year'].min()}–{df['Crop_Year'].max()}")

    st.write("")
    st.dataframe(df.head(50), use_container_width=True, hide_index=True)