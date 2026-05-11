import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
import os
import sys

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sys.path.append(BASE_DIR)

from tensorflow.keras.models import load_model

# MQTT STREAMING

# from streaming.consumer import latest_data

# DIGITAL TWIN

from environment.digital_twin import DigitalTwin
from models.dqn_agent import DQNAgent
import torch

# PAGE CONFIG

st.set_page_config(
    page_title="AI Pipeline Monitoring System",
    layout="wide"
)

st.title("🚀 AI Pipeline Monitoring System")

# LOAD LSTM MODEL

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models_saved",
    "lstm_model.keras"
)

model = load_model(
    MODEL_PATH,
    compile=False
)

# LOAD TRAINED DQN AGENT

state_size = 4

action_size = 5

trained_agent = DQNAgent(
    state_size,
    action_size
)

DQN_MODEL_PATH = os.path.join(
    BASE_DIR,
    "models_saved",
    "dqn_model.pth"
)

trained_agent.model.load_state_dict(
    torch.load(DQN_MODEL_PATH)
)

trained_agent.model.eval()

trained_agent.epsilon = 0

# INITIALIZE DIGITAL TWIN

twin = DigitalTwin()

twin.create_leak()

# DATA STORAGE

pressure_data = []

flow_data = []

# STREAMLIT PLACEHOLDERS

chart_placeholder = st.empty()

metric_col1, metric_col2 = st.columns(2)

probability_placeholder = metric_col1.empty()

severity_placeholder = metric_col2.empty()

status_placeholder = st.empty()

action_placeholder = st.empty()

# REAL-TIME LOOP

for _ in range(1000):
    
    # DIGITAL TWIN UPDATE

    state = twin.update()

    # MQTT DATA (IF AVAILABLE)

    # fallback to digital twin

    pressure = state["A"]["pressure"]

    flow = state["A"]["flow"]

    # SENSOR NOISE

    pressure += np.random.normal(0, 1)

    flow += np.random.normal(0, 1)

    # STORE DATA

    pressure_data.append(pressure)

    flow_data.append(flow)

    # Keep only recent values

    pressure_data = pressure_data[-100:]

    flow_data = flow_data[-100:]

    # CREATE DATAFRAME

    df = pd.DataFrame({
        "Pressure": pressure_data,
        "Flow": flow_data
    })

    # GRAPH PLOTTING

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(
        df["Pressure"],
        label="Pressure"
    )

    ax.plot(
        df["Flow"],
        label="Flow"
    )

    ax.set_title(
        "Real-Time Pipeline Monitoring"
    )

    ax.set_xlabel("Time")

    ax.set_ylabel("Sensor Values")

    ax.legend()

    chart_placeholder.pyplot(fig)

    plt.close(fig)

    # LSTM PREDICTION

    if len(pressure_data) >= 10:

        sequence = np.array([
            pressure_data[-10:],
            flow_data[-10:]
        ]).T

        sequence = sequence.reshape(
            1,
            10,
            2
        )

        prediction = model.predict(
            sequence,
            verbose=0
        )

        # LEAK SEVERITY

        severity = float(
            prediction[0][0]
        )

        # Clamp safely

        severity = max(
            0,
            min(severity, 1)
        )

        severity_percent = (
            severity * 100
        )

        # LEAK PROBABILITY

        leak_probability = severity_percent

        # SHOW METRICS

        probability_placeholder.metric(
            "Leak Probability",
            f"{leak_probability:.2f}%"
        )

        severity_placeholder.metric(
            "Leak Severity",
            f"{severity_percent:.2f}%"
        )

        # RL STATE

        rl_state = np.array([

            pressure,

            flow,

            leak_probability,

            severity_percent

        ], dtype=np.float32)

        # RL AGENT ACTION

        action_id = trained_agent.act(
            rl_state
        )

        # ACTION MAPPING

        action_map = {

            0: (
                "✅ Normal Monitoring",
                "SAFE"
            ),

            1: (
                "⚠ Reduce Pressure",
                "WARNING"
            ),

            2: (
                "🛑 Close Valve Section A",
                "HIGH RISK"
            ),

            3: (
                "🛑 Close Valve Section B",
                "HIGH RISK"
            ),

            4: (
                "🚨 Emergency Shutdown",
                "CRITICAL"
            )
        }

        action, status = action_map[action_id]

        status_placeholder.subheader(
            f"System Status: {status}"
        )

        action_placeholder.success(
            f"Action Taken: {action}"
        )

    # LOOP DELAY

    time.sleep(0.2)