import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

st.set_page_config(
    page_title="Fetal Health Monitor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Load trained pipeline
pipeline = joblib.load("loan_payback_pipeline.pkl")


# App Title
st.title("🩺 Fetal Health Prediction")
st.markdown("""
Predict fetal health status using CTG (Cardiotocography) measurements.

**Classes:**  
0 = Normal  
1 = Suspected  
2 = Pathological
""")

# Sidebar: Input Features
st.sidebar.header("Input CTG Measurements")

def user_input_features():

    baseline_value = st.sidebar.number_input(
        "Baseline Value (bpm)", 100.0, 180.0, 133.0,
        step=1.0, format="%.0f"
    )

    accelerations = st.sidebar.number_input(
        "Accelerations", 0.0, 0.5, 0.003,
        step=0.001, format="%.3f"
    )

    fetal_movement = st.sidebar.number_input(
        "Fetal Movement", 0.0, 0.5, 0.001,
        step=0.001, format="%.3f"
    )

    prolongued_decelerations = st.sidebar.number_input(
        "Prolonged Decelerations", 0.0, 0.01, 0.0,
        step=0.001, format="%.3f"
    )

    abnormal_short_term_variability = st.sidebar.number_input(
        "Abnormal Short-Term Variability", 12.0, 87.0, 47.0,
        step=1.0, format="%.0f"
    )

    mean_value_of_short_term_variability = st.sidebar.number_input(
        "Mean Short-Term Variability", 0.2, 7.0, 1.3,
        step=0.1, format="%.1f"
    )

    percentage_of_time_with_abnormal_long_term_variability = st.sidebar.number_input(
        "Abnormal Long-Term Variability (%)", 0.0, 100.0, 9.8,
        step=1.0, format="%.0f"
    )

    histogram_mode = st.sidebar.number_input(
        "Histogram Mode", 60.0, 187.0, 137.0,
        step=1.0, format="%.0f"
    )

    histogram_mean = st.sidebar.number_input(
        "Histogram Mean", 73.0, 182.0, 135.0,
        step=1.0, format="%.0f"
    )

    histogram_median = st.sidebar.number_input(
        "Histogram Median", 77.0, 186.0, 138.0,
        step=1.0, format="%.0f"
    )

    data = {
        "baseline value": baseline_value,
        "accelerations": accelerations,
        "fetal_movement": fetal_movement,
        "prolongued_decelerations": prolongued_decelerations,
        "abnormal_short_term_variability": abnormal_short_term_variability,
        "mean_value_of_short_term_variability": mean_value_of_short_term_variability,
        "percentage_of_time_with_abnormal_long_term_variability": percentage_of_time_with_abnormal_long_term_variability,
        "histogram_mode": histogram_mode,
        "histogram_mean": histogram_mean,
        "histogram_median": histogram_median
    }

    return pd.DataFrame([data])

input_df = user_input_features()

# Prediction Button (ONLY ONE)
if st.button("👶 Classify Fetal Health", key="predict_button"):

    prediction = pipeline.predict(input_df)
    prediction_proba = pipeline.predict_proba(input_df)

    status_map = {0: "Normal", 1: "Suspected", 2: "Pathological"}
    description_map = {
        0: "The fetus is healthy",
        1: "The fetus is at risk",
        2: "The fetus is in distress"
    }

    color_map = {
        0: "#2ecc71",
        1: "#f1c40f",
        2: "#e74c3c"
    }

    pred_class = prediction[0]

    # Colored Prediction Box
    st.subheader("Prediction")
    st.markdown(
        f"""
        <div style='
            background-color:{color_map[pred_class]};
            padding:15px;
            border-radius:8px;
            color:white;
            font-size:18px;
            font-weight:bold;
            text-align:center;
        '>
        Fetal Health Status: {status_map[pred_class]}
        </div>
        """,
        unsafe_allow_html=True
    )

    # Interpretation (no color)
    st.markdown(f"**Interpretation:** {description_map[pred_class]}")

    # Probability Chart
    st.subheader("Prediction Probabilities")

    probs = prediction_proba[0]

    fig = go.Figure()

    # Use class names on x-axis instead of numbers
    for cls in pipeline.classes_:
        fig.add_trace(go.Bar(
            x=[status_map[cls]],          # Class name
            y=[probs[cls]],               # Probability
            marker_color=color_map[cls],  # Matching color
            text=[f"{probs[cls]*100:.2f}%"], 
            textposition="outside"
        ))

    fig.update_layout(
        xaxis=dict(title="Fetal Health Status"),
        yaxis=dict(title="Probability", range=[0, 1]),
        showlegend=False
    )

    st.plotly_chart(fig, use_container_width=True)

# Footer
st.markdown("---")
st.caption("Model Version: 1.0.1 | Trained on Historical Data")         