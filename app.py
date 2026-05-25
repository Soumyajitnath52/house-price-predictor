import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        color: #6b7280;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea22, #764ba222);
        border: 1px solid #667eea44;
        border-radius: 12px;
        padding: 1rem 1.5rem;
        text-align: center;
    }
    .price-box {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        font-size: 2.5rem;
        font-weight: 800;
        margin: 1rem 0;
        box-shadow: 0 8px 32px #667eea44;
    }
    .stSlider > div > div > div > div { background: #667eea; }
</style>
""", unsafe_allow_html=True)


# ── Data generation & model training (cached) ─────────────────────────────────
@st.cache_resource
def train_model():
    np.random.seed(42)
    n = 2000

    area          = np.random.randint(500, 5000, n)
    bedrooms      = np.random.randint(1, 7, n)
    bathrooms     = np.random.randint(1, 5, n)
    age           = np.random.randint(0, 50, n)
    garage        = np.random.randint(0, 4, n)
    location_score= np.random.uniform(1, 10, n)
    floors        = np.random.randint(1, 4, n)
    pool          = np.random.randint(0, 2, n)

    price = (
        area          * 150
        + bedrooms    * 25_000
        + bathrooms   * 18_000
        - age         * 1_500
        + garage      * 12_000
        + location_score * 30_000
        + floors      * 10_000
        + pool        * 40_000
        + np.random.normal(0, 20_000, n)
    ).clip(50_000, 2_000_000)

    df = pd.DataFrame({
        "Area (sqft)": area, "Bedrooms": bedrooms, "Bathrooms": bathrooms,
        "Age (years)": age, "Garage Spaces": garage,
        "Location Score": location_score.round(1),
        "Floors": floors, "Pool": pool, "Price": price,
    })

    X = df.drop("Price", axis=1)
    y = df["Price"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    model = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05,
                                       max_depth=5, random_state=42)
    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)
    mae  = mean_absolute_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)

    return model, scaler, df, X.columns.tolist(), mae, r2, y_test.values, y_pred


model, scaler, df, feature_cols, mae, r2, y_test, y_pred = train_model()


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🏠 House Price Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Gradient Boosting ML model · Predict residential property prices instantly</div>',
            unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🔮 Predict Price", "📊 Model Performance", "📈 Data Insights"])


# ── TAB 1 · Predict ───────────────────────────────────────────────────────────
with tab1:
    st.subheader("Enter Property Details")
    col1, col2 = st.columns(2)

    with col1:
        area       = st.slider("Area (sqft)",        500,  5000, 1800, 50)
        bedrooms   = st.slider("Bedrooms",             1,     6,    3)
        bathrooms  = st.slider("Bathrooms",            1,     4,    2)
        age        = st.slider("Property Age (years)", 0,    50,   10)

    with col2:
        garage      = st.slider("Garage Spaces",  0, 3, 1)
        loc_score   = st.slider("Location Score (1-10)", 1.0, 10.0, 6.5, 0.1)
        floors      = st.slider("Number of Floors", 1, 3, 1)
        pool        = st.selectbox("Swimming Pool", ["No", "Yes"])

    pool_val = 1 if pool == "Yes" else 0

    if st.button("🔮 Predict Price", use_container_width=True):
        inp = np.array([[area, bedrooms, bathrooms, age, garage, loc_score, floors, pool_val]])
        inp_s = scaler.transform(inp)
        price = model.predict(inp_s)[0]

        low, high = price * 0.92, price * 1.08
        st.markdown(f'<div class="price-box">💰 ${price:,.0f}</div>', unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Conservative Estimate", f"${low:,.0f}")
        c2.metric("Predicted Price",        f"${price:,.0f}")
        c3.metric("Optimistic Estimate",    f"${high:,.0f}")

        st.info(f"📏 Price per sqft: **${price/area:,.0f}**  |  "
                f"📊 Model Confidence (R²): **{r2:.1%}**")

        # Feature importance mini-chart
        st.markdown("#### What's driving this estimate?")
        importances = model.feature_importances_
        fi_df = pd.DataFrame({"Feature": feature_cols, "Importance": importances})\
                  .sort_values("Importance", ascending=True)

        fig, ax = plt.subplots(figsize=(7, 3.5))
        fig.patch.set_alpha(0)
        ax.set_facecolor("none")
        bars = ax.barh(fi_df["Feature"], fi_df["Importance"],
                       color=plt.cm.viridis(np.linspace(0.3, 0.9, len(fi_df))))
        ax.set_xlabel("Importance", color="#6b7280")
        ax.tick_params(colors="#6b7280")
        for spine in ax.spines.values(): spine.set_visible(False)
        st.pyplot(fig, use_container_width=True)


# ── TAB 2 · Model Performance ─────────────────────────────────────────────────
with tab2:
    st.subheader("Model Performance Metrics")
    c1, c2, c3 = st.columns(3)
    c1.metric("R² Score",           f"{r2:.4f}",      help="Closer to 1 is better")
    c2.metric("Mean Abs. Error",    f"${mae:,.0f}",   help="Average prediction error")
    c3.metric("Algorithm",          "Gradient Boosting")

    st.markdown("#### Actual vs Predicted Prices")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.patch.set_alpha(0)

    # Scatter
    axes[0].set_facecolor("none")
    axes[0].scatter(y_test/1e6, y_pred/1e6, alpha=0.4, color="#667eea", s=18)
    mn, mx = min(y_test.min(), y_pred.min())/1e6, max(y_test.max(), y_pred.max())/1e6
    axes[0].plot([mn, mx], [mn, mx], "r--", lw=1.5, label="Perfect prediction")
    axes[0].set_xlabel("Actual Price ($M)", color="#6b7280")
    axes[0].set_ylabel("Predicted Price ($M)", color="#6b7280")
    axes[0].set_title("Actual vs Predicted", color="#374151", fontweight="bold")
    axes[0].legend()
    axes[0].tick_params(colors="#6b7280")
    for s in axes[0].spines.values(): s.set_visible(False)

    # Residuals
    residuals = y_test - y_pred
    axes[1].set_facecolor("none")
    axes[1].hist(residuals/1e3, bins=40, color="#764ba2", alpha=0.75, edgecolor="white")
    axes[1].axvline(0, color="red", linestyle="--", lw=1.5)
    axes[1].set_xlabel("Residual ($K)", color="#6b7280")
    axes[1].set_ylabel("Frequency", color="#6b7280")
    axes[1].set_title("Residuals Distribution", color="#374151", fontweight="bold")
    axes[1].tick_params(colors="#6b7280")
    for s in axes[1].spines.values(): s.set_visible(False)

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)


# ── TAB 3 · Data Insights ─────────────────────────────────────────────────────
with tab3:
    st.subheader("Dataset Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", f"{len(df):,}")
    c2.metric("Avg Price",     f"${df['Price'].mean():,.0f}")
    c3.metric("Min Price",     f"${df['Price'].min():,.0f}")
    c4.metric("Max Price",     f"${df['Price'].max():,.0f}")

    st.markdown("#### Price Distribution")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_alpha(0)

    axes[0].set_facecolor("none")
    axes[0].hist(df["Price"]/1e6, bins=50, color="#667eea", alpha=0.8, edgecolor="white")
    axes[0].set_xlabel("Price ($M)", color="#6b7280")
    axes[0].set_ylabel("Count", color="#6b7280")
    axes[0].set_title("Price Distribution", color="#374151", fontweight="bold")
    axes[0].tick_params(colors="#6b7280")
    for s in axes[0].spines.values(): s.set_visible(False)

    axes[1].set_facecolor("none")
    axes[1].scatter(df["Area (sqft)"], df["Price"]/1e6,
                    alpha=0.15, color="#764ba2", s=8)
    axes[1].set_xlabel("Area (sqft)", color="#6b7280")
    axes[1].set_ylabel("Price ($M)", color="#6b7280")
    axes[1].set_title("Area vs Price", color="#374151", fontweight="bold")
    axes[1].tick_params(colors="#6b7280")
    for s in axes[1].spines.values(): s.set_visible(False)

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

    st.markdown("#### Sample Data")
    st.dataframe(df.sample(10, random_state=1).reset_index(drop=True)
                   .style.format({"Price": "${:,.0f}", "Location Score": "{:.1f}"}),
                 use_container_width=True)


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<center style='color:#9ca3af;font-size:0.85rem'>"
    "Built with Streamlit · Gradient Boosting Regressor · scikit-learn"
    "</center>",
    unsafe_allow_html=True,
)
