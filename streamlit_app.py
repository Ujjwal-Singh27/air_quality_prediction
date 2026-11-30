"""
Delhi Air Pollution Prediction - Streamlit App
Run with: streamlit run streamlit_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Page config
st.set_page_config(
    page_title="Delhi PM2.5 Predictor",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f2937;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #6b7280;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        color: white;
        text-align: center;
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
    }
    .metric-label {
        font-size: 0.9rem;
        opacity: 0.9;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem;
        border-radius: 8px;
        font-weight: 600;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    """Load trained models and artifacts"""
    try:
        rf_model = joblib.load('rf_model.pkl')
        xgb_model = joblib.load('xgb_model.pkl')
        scaler = joblib.load('scaler.pkl')
        feature_cols = joblib.load('feature_cols.pkl')
        return rf_model, xgb_model, scaler, feature_cols, None
    except FileNotFoundError as e:
        return None, None, None, None, str(e)
    except Exception as e:
        return None, None, None, None, str(e)

def create_lag_features(df, target='pm2_5'):
    """Create the same lag features used in training"""
    df = df.copy()

    # Ensure date is datetime
    df['date'] = pd.to_datetime(df['date'], dayfirst=True)
    df = df.sort_values('date').reset_index(drop=True)

    # 1. LAG FEATURES
    for lag in [1, 2, 3, 7, 14, 30]:
        df[f'{target}_lag_{lag}'] = df[target].shift(lag)

    # 2. ROLLING AVERAGES (with min_periods=1 to match training)
    for window in [3, 7, 14, 30]:
        df[f'{target}_rolling_mean_{window}'] = df[target].rolling(window, min_periods=1).mean()
        df[f'{target}_rolling_std_{window}'] = df[target].rolling(window, min_periods=1).std()

    # 3. TIME FEATURES
    df['month'] = df['date'].dt.month
    df['day_of_week'] = df['date'].dt.dayofweek
    df['day_of_year'] = df['date'].dt.dayofyear

    # 4. CYCLICAL ENCODING
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)

    # 5. OTHER POLLUTANTS LAG 1
    other_pollutants = ['pm10', 'no2', 'co', 'so2', 'o3']
    for p in other_pollutants:
        if p in df.columns:
            df[f'{p}_lag_1'] = df[p].shift(1)

    return df

def prepare_input(data, feature_cols, scaler, model_type='rf'):
    """Prepare input data for prediction"""
    # Create lag features
    df_feat = create_lag_features(data)

    # Drop first 30 rows (lag warmup) - same as training
    df_model = df_feat.iloc[30:].copy().reset_index(drop=True)

    # Select only numeric feature columns that exist
    available_features = [c for c in feature_cols if c in df_model.columns]
    missing_features = [c for c in feature_cols if c not in df_model.columns]

    if missing_features:
        st.warning(f"Missing features (filled with 0): {missing_features[:5]}...")
        for f in missing_features:
            df_model[f] = 0

    X = df_model[feature_cols]

    # Fill NaN values in features (from lag/rolling warmup or missing data)
    X = X.fillna(0)

    # Scale if XGBoost
    if model_type == 'xgb':
        X = scaler.transform(X)

    return X, df_model

def main():
    # Header
    st.markdown('<div class="main-header">🌫️ Delhi PM2.5 Predictor</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Predict next-day PM2.5 using Random Forest & XGBoost models trained on 10 years of Delhi air quality data</div>', unsafe_allow_html=True)

    # Load models
    rf_model, xgb_model, scaler, feature_cols, error = load_models()

    if error:
        st.error(f"""
        **Models not found!** Please run the training notebook first to generate:
        - `rf_model.pkl`
        - `xgb_model.pkl`
        - `scaler.pkl`
        - `feature_cols.pkl`

        Error: {error}
        """)
        st.stop()

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")

        model_choice = st.selectbox(
            "Select Model",
            ["Random Forest", "XGBoost", "Both (Compare)"],
            index=0
        )

        st.divider()

        input_method = st.radio(
            "Input Method",
            ["📁 Upload CSV", "📝 Manual Entry", "📊 Use Sample Data"],
            index=0
        )

        st.divider()

        st.info("""
        **Required CSV columns:**
        - `date` (DD-MM-YYYY or YYYY-MM-DD)
        - `pm2_5` (target - historical values)
        - Optional: `pm10`, `no2`, `co`, `so2`, `o3`

        **Minimum rows:** 31 (30 for lag warmup + 1 to predict)
        """)

    # Main content area
    if input_method == "📁 Upload CSV":
        uploaded_file = st.file_uploader("Upload your Delhi air quality CSV", type=['csv'])

        # Initialize session state for dataframe
        if 'df' not in st.session_state:
            st.session_state['df'] = None

        df = None

        if uploaded_file:
            try:
                df = pd.read_csv(uploaded_file, dayfirst=True)
                st.session_state['df'] = df  # Save to session
                st.success(f"✅ Loaded {len(df)} rows — saved for this session")
            except Exception as e:
                st.error(f"Error reading file: {e}")

        elif st.session_state['df'] is not None:
            df = st.session_state['df']
            st.info("📋 Using data from current session (uploaded earlier)")
            if st.button("🗑️ Clear & Upload New File"):
                st.session_state['df'] = None
                st.rerun()

        if df is not None:
            st.success(f"✅ Ready: {len(df)} rows, {len(df.columns)} columns")

            # Show preview
            with st.expander("📋 Data Preview", expanded=False):
                st.dataframe(df.head(10), use_container_width=True)
                st.write("**Columns:**", list(df.columns))
                st.write("**Date range:**", df['date'].min(), "to", df['date'].max() if 'date' in df.columns else "N/A")

            # Check required columns
            if 'date' not in df.columns or 'pm2_5' not in df.columns:
                st.error("CSV must contain 'date' and 'pm2_5' columns!")
                st.stop()

            # Predict button
            if st.button("🚀 Generate Predictions", type="primary"):
                    with st.spinner("Creating features and predicting..."):
                        X, df_model = prepare_input(df, feature_cols, scaler)

                        if len(X) == 0:
                            st.error("Not enough data after feature engineering. Need at least 31 rows.")
                            st.stop()

                        # Make predictions
                        predictions = {}

                        if model_choice in ["Random Forest", "Both (Compare)"]:
                            pred_rf = rf_model.predict(X)
                            predictions['Random Forest'] = pred_rf

                        if model_choice in ["XGBoost", "Both (Compare)"]:
                            pred_xgb = xgb_model.predict(X)
                            predictions['XGBoost'] = pred_xgb

                        # Results
                        results_df = df_model[['date', 'pm2_5']].copy()
                        results_df = results_df.rename(columns={'pm2_5': 'Actual PM2.5'})

                        for name, pred in predictions.items():
                            results_df[f'{name} Predicted'] = pred

                        # Show last 30 predictions
                        st.success(f"✅ Generated predictions for {len(results_df)} days")

                        # Metrics
                        col1, col2, col3 = st.columns(3)
                        actual = results_df['Actual PM2.5'].values

                        for i, (name, pred) in enumerate(predictions.items()):
                            with [col1, col2, col3][i]:
                                # Mask out NaN values for valid metric calculation
                                valid_mask = ~(np.isnan(actual) | np.isnan(pred))
                                if valid_mask.sum() == 0:
                                    rmse, mae, r2 = np.nan, np.nan, np.nan
                                else:
                                    a, p = actual[valid_mask], pred[valid_mask]
                                    rmse = np.sqrt(np.mean((a - p) ** 2))
                                    mae = np.mean(np.abs(a - p))
                                    r2 = 1 - np.sum((a - p) ** 2) / np.sum((a - np.mean(a)) ** 2)

                                st.markdown(f"""
                                <div class="metric-card">
                                    <div class="metric-label">{name}</div>
                                    <div class="metric-value">{rmse:.1f}</div>
                                    <div class="metric-label">RMSE</div>
                                </div>
                                """, unsafe_allow_html=True)

                        # Plot
                        st.subheader("📈 Predictions vs Actual")

                        fig = go.Figure()
                        fig.add_trace(go.Scatter(
                            x=results_df['date'], y=results_df['Actual PM2.5'],
                            name='Actual', line=dict(color='#1f2937', width=2)
                        ))

                        colors = {'Random Forest': '#22c55e', 'XGBoost': '#f97316'}
                        for name, pred in predictions.items():
                            fig.add_trace(go.Scatter(
                                x=results_df['date'], y=pred,
                                name=f'{name} Predicted',
                                line=dict(color=colors.get(name, '#667eea'), width=2, dash='dot')
                            ))

                        fig.update_layout(
                            height=500,
                            xaxis_title="Date",
                            yaxis_title="PM2.5 (µg/m³)",
                            hovermode='x unified',
                            template='plotly_white',
                            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                        )
                        st.plotly_chart(fig, use_container_width=True)

                        # Scatter plot
                        if len(predictions) > 0:
                            st.subheader("🎯 Predicted vs Actual")
                            fig2 = go.Figure()

                            for name, pred in predictions.items():
                                fig2.add_trace(go.Scatter(
                                    x=actual, y=pred,
                                    mode='markers', name=name,
                                    marker=dict(size=6, opacity=0.6, color=colors.get(name, '#667eea'))
                                ))

                            # Perfect prediction line
                            min_val, max_val = actual.min(), actual.max()
                            fig2.add_trace(go.Scatter(
                                x=[min_val, max_val], y=[min_val, max_val],
                                mode='lines', name='Perfect', line=dict(color='red', dash='dash')
                            ))

                            fig2.update_layout(
                                height=400,
                                xaxis_title="Actual PM2.5",
                                yaxis_title="Predicted PM2.5",
                                template='plotly_white'
                            )
                            st.plotly_chart(fig2, use_container_width=True)

                        # Download results
                        csv = results_df.to_csv(index=False)
                        st.download_button(
                            "📥 Download Predictions CSV",
                            csv,
                            "delhi_pm25_predictions.csv",
                            "text/csv"
                        )

                        # Show recent predictions table
                        st.subheader("📋 Recent Predictions (Last 10)")
                        display_df = results_df.tail(10).copy()
                        display_df['date'] = display_df['date'].dt.strftime('%Y-%m-%d')
                        st.dataframe(display_df, use_container_width=True)

    elif input_method == "📝 Manual Entry":
        st.subheader("Enter Recent Historical Data")
        st.caption("Enter at least 30 days of PM2.5 data to predict the next day")

        # Date range input
        col1, col2 = st.columns(2)
        with col1:
            start_date = st.date_input("Start Date", value=pd.Timestamp.now() - pd.Timedelta(days=30))
        with col2:
            end_date = st.date_input("End Date", value=pd.Timestamp.now() - pd.Timedelta(days=1))

        if start_date >= end_date:
            st.error("Start date must be before end date")
            st.stop()

        # Generate date range
        dates = pd.date_range(start=start_date, end=end_date, freq='D')

        if len(dates) < 30:
            st.warning(f"Need at least 30 days, you have {len(dates)}. Adding more days...")
            dates = pd.date_range(end=end_date, periods=30, freq='D')

        # Data entry
        st.write("**PM2.5 Values (µg/m³)** - Enter values for each day:")

        # Create input grid
        num_cols = 5
        pm25_values = {}

        for i, date in enumerate(dates):
            col_idx = i % num_cols
            if col_idx == 0:
                cols = st.columns(num_cols)
            with cols[col_idx]:
                pm25_values[date] = st.number_input(
                    date.strftime('%m/%d'),
                    min_value=0.0,
                    max_value=1000.0,
                    value=150.0,
                    step=1.0,
                    key=f"pm25_{i}",
                    label_visibility="collapsed"
                )

        # Optional other pollutants
        with st.expander("🔧 Advanced: Other Pollutants (Optional)"):
            other_pollutants = ['pm10', 'no2', 'co', 'so2', 'o3']
            other_values = {}
            for p in other_pollutants:
                other_values[p] = {}
                st.write(f"**{p.upper()}**")
                for i, date in enumerate(dates):
                    col_idx = i % num_cols
                    if col_idx == 0:
                        cols = st.columns(num_cols)
                    with cols[col_idx]:
                        other_values[p][date] = st.number_input(
                            f"{p}_{date.strftime('%m/%d')}",
                            min_value=0.0,
                            value=50.0 if p != 'co' else 1.0,
                            step=1.0,
                            key=f"{p}_{i}",
                            label_visibility="collapsed"
                        )

        if st.button("🚀 Predict Next Day", type="primary"):
            # Build dataframe
            df = pd.DataFrame({'date': dates, 'pm2_5': [pm25_values[d] for d in dates]})
            for p in other_pollutants:
                df[p] = [other_values[p][d] for d in dates]

            with st.spinner("Predicting..."):
                X, df_model = prepare_input(df, feature_cols, scaler)

                if len(X) == 0:
                    st.error("Not enough data")
                    st.stop()

                # Get last row prediction (next day)
                last_X = X[-1:].reshape(1, -1)

                if model_choice in ["Random Forest", "Both (Compare)"]:
                    pred_rf = rf_model.predict(last_X)[0]
                    st.metric("🌲 Random Forest Prediction", f"{pred_rf:.1f} µg/m³")

                if model_choice in ["XGBoost", "Both (Compare)"]:
                    pred_xgb = xgb_model.predict(last_X)[0]
                    st.metric("🚀 XGBoost Prediction", f"{pred_xgb:.1f} µg/m³")

                # AQI category
                def get_aqi_category(pm25):
                    if pm25 <= 30: return "Good 🟢"
                    elif pm25 <= 60: return "Satisfactory 🟡"
                    elif pm25 <= 90: return "Moderate 🟠"
                    elif pm25 <= 120: return "Poor 🔴"
                    elif pm25 <= 250: return "Very Poor 🟣"
                    else: return "Severe 🟤"

                for name, pred in [("RF", pred_rf), ("XGB", pred_xgb)]:
                    if model_choice in ["Random Forest", "Both (Compare)"] or name == "XGB":
                        cat = get_aqi_category(pred)
                        st.info(f"**{name} AQI Category:** {cat}")

    else:  # Sample Data
        st.subheader("📊 Using Sample Data")
        st.write("Generating synthetic Delhi-like data for demo...")

        # Create sample data
        np.random.seed(42)
        dates = pd.date_range(end=pd.Timestamp.now() - pd.Timedelta(days=1), periods=60, freq='D')

        # Seasonal pattern (higher in winter)
        base = 150 + 50 * np.sin(2 * np.pi * dates.dayofyear / 365 - np.pi/2)
        noise = np.random.normal(0, 30, len(dates))
        pm25 = np.maximum(base + noise, 10)

        # Other pollutants correlated with PM2.5
        df = pd.DataFrame({
            'date': dates,
            'pm2_5': pm25,
            'pm10': pm25 * 1.5 + np.random.normal(0, 20, len(dates)),
            'no2': pm25 * 0.3 + np.random.normal(0, 10, len(dates)),
            'co': pm25 * 0.01 + np.random.normal(0, 0.2, len(dates)),
            'so2': pm25 * 0.1 + np.random.normal(0, 5, len(dates)),
            'o3': 50 - pm25 * 0.1 + np.random.normal(0, 10, len(dates))
        })
        df = df.clip(lower=0)

        st.success("Sample data generated!")
        with st.expander("View Sample Data"):
            st.dataframe(df.tail(10), use_container_width=True)

        if st.button("🚀 Run Prediction on Sample", type="primary"):
            with st.spinner("Predicting..."):
                X, df_model = prepare_input(df, feature_cols, scaler)

                predictions = {}
                if model_choice in ["Random Forest", "Both (Compare)"]:
                    predictions['Random Forest'] = rf_model.predict(X)
                if model_choice in ["XGBoost", "Both (Compare)"]:
                    predictions['XGBoost'] = xgb_model.predict(X)

                # Results
                results_df = df_model[['date', 'pm2_5']].copy()
                results_df = results_df.rename(columns={'pm2_5': 'Actual PM2.5'})
                for name, pred in predictions.items():
                    results_df[f'{name} Predicted'] = pred

                # Plot
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=results_df['date'], y=results_df['Actual PM2.5'],
                    name='Actual', line=dict(color='#1f2937', width=2)
                ))
                colors = {'Random Forest': '#22c55e', 'XGBoost': '#f97316'}
                for name, pred in predictions.items():
                    fig.add_trace(go.Scatter(
                        x=results_df['date'], y=pred,
                        name=f'{name} Predicted',
                        line=dict(color=colors.get(name, '#667eea'), width=2, dash='dot')
                    ))

                fig.update_layout(height=500, template='plotly_white',
                                xaxis_title="Date", yaxis_title="PM2.5 (µg/m³)",
                                hovermode='x unified')
                st.plotly_chart(fig, use_container_width=True)

                # Next day prediction
                last_X = X[-1:].reshape(1, -1)
                st.subheader("🔮 Next Day Prediction")
                if model_choice in ["Random Forest", "Both (Compare)"]:
                    st.metric("🌲 Random Forest", f"{rf_model.predict(last_X)[0]:.1f} µg/m³")
                if model_choice in ["XGBoost", "Both (Compare)"]:
                    st.metric("🚀 XGBoost", f"{xgb_model.predict(last_X)[0]:.1f} µg/m³")

if __name__ == "__main__":
    main()
