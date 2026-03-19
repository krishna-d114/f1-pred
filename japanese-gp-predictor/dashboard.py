import streamlit as st
import pandas as pd
import json
import plotly.graph_objects as go
import sys
import os

sys.path.append(os.path.dirname(__file__))
import predictor
import run_fake

st.set_page_config(page_title="🏎️ Japanese GP Predictor", page_icon="🏎️", layout="wide")

st.title("🏎️ 2026 Japanese GP Predictor")
st.markdown("Monte Carlo Race Simulation System for Suzuka Circuit.")
st.markdown("---")

st.sidebar.header("Data Inputs")
mode = st.sidebar.radio("Input Mode", [
    "Auto-Pull Live FastF1 Data", 
    "Use Placeholder (Fake) Data", 
    "Provide Real Session Data"
])

if mode == "Auto-Pull Live FastF1 Data":
    st.sidebar.success("Will dynamically fetch the latest 2026 FP1, FP2, Sprint and Championship Standings telemetry right from FastF1!")
    fp1_data, fp2_data, sprint_data, points_data = [], [], [], [] # Flag to fetch inside the button
elif mode == "Use Placeholder (Fake) Data":
    st.sidebar.info("Using statistically plausible fake driver data for demonstration purposes, heavily weighting Mercedes.")
    fp1_data = run_fake.fp1
    fp2_data = run_fake.fp2
    sprint_data = run_fake.sprint
    points_data = run_fake.points
else:
    st.sidebar.markdown("Paste session data as JSON lists.")
    fp1_str = st.sidebar.text_area("FP1 JSON", "[]", height=75)
    fp2_str = st.sidebar.text_area("FP2 JSON", "[]", height=75)
    sprint_str = st.sidebar.text_area("Sprint JSON", "[]", height=75)
    points_str = st.sidebar.text_area("Championship Points JSON", "[]", height=75)
    
    try:
        fp1_data = json.loads(fp1_str)
        fp2_data = json.loads(fp2_str)
        sprint_data = json.loads(sprint_str)
        points_data = json.loads(points_str)
    except:
        st.sidebar.error("Invalid JSON format. Please ensure strict JSON lists of dicts.")
        st.stop()

if st.sidebar.button("Run Simulation 🔄", type="primary"):
    if mode == "Auto-Pull Live FastF1 Data":
        with st.spinner("Connecting to FastF1 Telemetry Network to pull 2026 Japan GP sessions..."):
            fp1_data, fp2_data, sprint_data, points_data = predictor.fetch_live_inputs(2026, "Japan")
            
    if not fp1_data or not fp2_data or not sprint_data:
        if mode == "Auto-Pull Live FastF1 Data":
            st.error("FastF1 auto-pull failed. This usually means the 2026 Japanese GP sessions have not actually occurred yet! Use 'Fake Data' mode to test the UI.")
        else:
            st.error("Please provide all valid JSON inputs to run the simulation!")
    else:
        with st.spinner("Fetching FastF1 Historical Data & Running 100k Simulations..."):
            chaos = predictor.calculate_chaos_coefficient()
            drivers = pd.DataFrame(sprint_data)['driver'].unique()
            suzuka_history = predictor.get_suzuka_driver_history(drivers)
            
            base_scores = predictor.calculate_base_scores(fp1_data, fp2_data, sprint_data, points_data, suzuka_history)
            final_predictions = predictor.run_monte_carlo(base_scores, chaos)
            
            st.success("Simulation Complete!")
            
            # --- Top Metrics ---
            col1, col2, col3, col4 = st.columns(4)
            if len(final_predictions) >= 3:
                p1 = final_predictions.iloc[0]
                p2 = final_predictions.iloc[1]
                p3 = final_predictions.iloc[2]
                
                col1.metric("🏆 Predicted Winner", p1['driver'], f"{p1['win_prob']:.1f}% win prob")
                col2.metric("🥈 Predicted P2", p2['driver'], f"{p2['win_prob']:.1f}% win prob")
                col3.metric("🥉 Predicted P3", p3['driver'], f"{p3['win_prob']:.1f}% win prob")
                col4.metric("🌀 Chaos Coefficient", f"{chaos:.2f}", "Suzuka Variance Baseline")
            
            st.markdown("---")
            
            # --- Visualizations ---
            st.subheader("🏁 Win & Podium Probabilities")
            
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=final_predictions['driver'], 
                y=final_predictions['win_prob'], 
                name="Win Probability %",
                marker_color="#00D2BE"
            ))
            fig.add_trace(go.Bar(
                x=final_predictions['driver'], 
                y=final_predictions['podium_prob'], 
                name="Podium Probability %",
                marker_color="#DC0000"
            ))
            fig.update_layout(barmode='group')
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("---")
            st.subheader("📊 Full Predictions Table")
            
            st.dataframe(final_predictions.style.format({
                'win_prob': '{:.2f}%',
                'podium_prob': '{:.2f}%',
                'exp_position': '{:.2f}',
                'std_dev': '{:.2f}'
            }), use_container_width=True)
