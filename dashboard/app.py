import streamlit as st
import pandas as pd
import plotly.express as px
import time
import json
import os
from pathlib import Path

# Page config
st.set_page_config(page_title="Federated Learning Health Monitor", layout="wide")
st.title("🏥 Federated Learning for Pneumonia Detection")
st.markdown("""
**Live Dashboard** monitoring the training of a model across multiple hospitals using **Differential Privacy** and **Secure Aggregation**.
""")

# Sidebar for controls
with st.sidebar:
    st.header("Configuration")
    num_clients = st.slider("Number of Clients", 2, 5, 3)
    dp_noise = st.slider("DP Noise Multiplier (σ)", 0.1, 2.0, 0.7, 0.1)
    dp_clip = st.slider("DP Gradient Clip", 0.5, 5.0, 1.0, 0.1)

    if st.button("Start Federated Training", type="primary"):
        # This would trigger the training run in a real setup
        # For now, we'll just simulate reading from a file
        st.session_state.run_started = True
        st.info("Training started! Watching for results...")

# Main content area
col1, col2 = st.columns(2)

with col1:
    st.subheader("Training Progress")
    progress_placeholder = st.empty()
    metrics_placeholder = st.empty()

with col2:
    st.subheader("Privacy Cost (ε) over Rounds")
    privacy_chart = st.empty()

    st.subheader("Model Accuracy over Rounds")
    accuracy_chart = st.empty()

# Placeholder for results
if 'results' not in st.session_state:
    st.session_state.results = []

# Simulate watching a metrics file (in a real app, this would be a live database or message queue)
metrics_file = Path("metrics/metrics.json")

if st.session_state.get('run_started'):
    for i in range(1, 11):  # Simulate 10 rounds
        # Simulate new data being written
        simulated_round_data = {
            "round": i,
            "accuracy_avg": min(0.5 + (i * 0.05) + (np.random.random() * 0.1), 0.95),
            "dp_epsilon_avg": 0.5 + (i * 0.3),
            "clients_this_round": num_clients
        }
        st.session_state.results.append(simulated_round_data)

        # Update progress
        progress_placeholder.progress(i/10, text=f"Round {i}/10 completed")
        
        # Update metrics
        latest = st.session_state.results[-1]
        metrics_placeholder.metric("Current Accuracy", f"{latest['accuracy_avg']:.2%}")
        metrics_placeholder.metric("Privacy Cost (ε)", f"{latest['dp_epsilon_avg']:.2f}")
        
        # Update charts
        df = pd.DataFrame(st.session_state.results)
        if not df.empty:
            fig_privacy = px.line(df, x='round', y='dp_epsilon_avg', 
                                 title='Cumulative Privacy Budget Spend',
                                 labels={'dp_epsilon_avg': 'ε (epsilon)'})
            privacy_chart.plotly_chart(fig_privacy, use_container_width=True)
            
            fig_accuracy = px.line(df, x='round', y='accuracy_avg', 
                                  title='Global Model Accuracy',
                                  labels={'accuracy_avg': 'Accuracy'})
            accuracy_chart.plotly_chart(fig_accuracy, use_container_width=True)
        
        time.sleep(2)  # Simulate time between rounds

    st.balloons()
    st.success("Federated training completed successfully!")