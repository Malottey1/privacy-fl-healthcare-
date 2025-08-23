import streamlit as st
import pandas as pd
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
        st.session_state.run_started = True
        st.info("Training started! Watching for results...")

# Main content area
col1, col2 = st.columns(2)

with col1:
    st.subheader("Training Progress")
    progress_placeholder = st.empty()
    metrics_placeholder = st.empty()

with col2:
    st.subheader("Training Metrics")
    
    if 'results' not in st.session_state:
        st.session_state.results = []
    
    if st.session_state.get('run_started'):
        for i in range(1, 6):  # Simulate 5 rounds
            # Simulate data
            simulated_data = {
                "round": i,
                "accuracy": min(0.5 + (i * 0.08) + (0.02 * i), 0.85),
                "privacy_epsilon": 0.3 + (i * 0.4),
                "loss": max(0.8 - (i * 0.1), 0.2)
            }
            st.session_state.results.append(simulated_data)
            
            # Update progress
            progress_placeholder.progress(i/5, text=f"Round {i}/5 completed")
            
            # Update metrics
            latest = st.session_state.results[-1]
            metrics_placeholder.metric("Accuracy", f"{latest['accuracy']:.2%}")
            metrics_placeholder.metric("Privacy Cost (ε)", f"{latest['privacy_epsilon']:.2f}")
            metrics_placeholder.metric("Loss", f"{latest['loss']:.3f}")
            
            # Show results table
            df = pd.DataFrame(st.session_state.results)
            st.dataframe(df.style.format({
                'accuracy': '{:.2%}',
                'privacy_epsilon': '{:.2f}',
                'loss': '{:.3f}'
            }))
            
            time.sleep(2)  # Simulate time between rounds

        st.balloons()
        st.success("Federated training completed successfully!")
    else:
        st.info("Click 'Start Federated Training' to begin simulation")