# 🧠 DeepLearning-PipelineGuardian

An AI-powered intelligent oil & gas pipeline monitoring system that combines Deep Learning, Digital Twin simulation, and Reinforcement Learning for real-time leak detection, severity prediction, anomaly monitoring, and autonomous valve control.

---

# Key Features ✨

- 📈 Real-time pressure and flow monitoring dashboard
- 🧠 Deep Learning-based leak detection using LSTM
- 🔍 Leak severity prediction and probability estimation
- 🏭 Digital Twin simulation for realistic pipeline behavior
- 🤖 Reinforcement Learning (DQN) for autonomous control decisions
- 🚨 Intelligent emergency shutdown and valve isolation logic
- 📊 Real-time visualization using Streamlit
- 🔄 Multi-section pipeline simulation (A/B/C zones)
- ⚡ Autonomous AI-based response system
- 🛢️ Industrial pipeline monitoring architecture

---

# Technology Stack 🛠️

### Language
- Python

### Deep Learning
- TensorFlow / Keras
- LSTM Networks

### Reinforcement Learning
- PyTorch
- Deep Q-Network (DQN)

### Dashboard & Visualization
- Streamlit
- Matplotlib
- Pandas
- NumPy

### Simulation & Monitoring
- Digital Twin Simulation
- Sensor Data Simulation
- Real-Time Pipeline Analytics

### Streaming (Optional)
- MQTT
- Paho-MQTT

---

# 🚀 System Architecture

```text
Digital Twin Simulation
        ↓
Sensor Data Generation
        ↓
LSTM Leak Detection
        ↓
Leak Severity Prediction
        ↓
DQN Reinforcement Agent
        ↓
Autonomous Valve Decisions
        ↓
Real-Time Monitoring Dashboard
```

---

# 🚀 Setup and Installation

## Prerequisites

Make sure the following are installed:

- Python 3.11+
- pip
- Virtual Environment support

---

# 1. Clone the Repository

```bash
git clone https://github.com/your-username/DeepLearning-PipelineGuardian.git

cd DeepLearning-PipelineGuardian
```

---

# 2. Create Virtual Environment

## Windows

```bash
python -m venv myenv

myenv\Scripts\activate
```

## macOS/Linux

```bash
python3 -m venv myenv

source myenv/bin/activate
```

---

# 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 📂 Project Structure

```text
DeepLearning-PipelineGuardian/
│
├── app/
│   └── dashboard.py
│
├── environment/
│   ├── digital_twin.py
│   └── pipeline_env.py
│
├── models/
│   ├── lstm_model.py
│   └── dqn_agent.py
│
├── data/
│   └── simulate_data.py
│
├── streaming/
│   ├── producer.py
│   └── consumer.py
│
├── utils/
│   └── preprocessing.py
│
├── models_saved/
│
├── train_rl.py
├── main.py
├── requirements.txt
└── README.md
```

---

# 🧠 Deep Learning Pipeline

The system uses an LSTM-based neural network to:

- Learn temporal pressure-flow patterns
- Detect pipeline anomalies
- Predict leak probability
- Estimate leak severity

Input Features:

- Pressure
- Flow Rate
- Sequential Sensor Windows

Output:

- Leak Severity Score
- Leak Probability

---

# 🤖 Reinforcement Learning Pipeline

A DQN (Deep Q-Network) agent learns optimal pipeline control policies.

## RL Actions

| Action ID | Decision |
|---|---|
| 0 | Normal Monitoring |
| 1 | Reduce Pressure |
| 2 | Close Valve Section A |
| 3 | Close Valve Section B |
| 4 | Emergency Shutdown |

## RL Objectives

- Minimize leakage loss
- Prevent catastrophic failures
- Reduce unnecessary shutdowns
- Optimize operational safety

---

# 🏭 Digital Twin Simulation

The Digital Twin simulates:

- Pressure dynamics
- Flow degradation
- Leak propagation
- Section-wise pipeline behavior
- Sensor noise

This creates realistic industrial monitoring scenarios.

---

# ▶️ How to Run the Project

## Step 1 — Train LSTM Model

```bash
python main.py
```

This generates:

```text
models_saved/lstm_model.keras
```

---

## Step 2 — Train DQN Agent

```bash
python train_rl.py
```

This generates:

```text
models_saved/dqn_model.pth
```

---

## Step 3 — Run Dashboard

```bash
streamlit run app/dashboard.py
```

Dashboard opens at:

```text
http://localhost:8501
```

---

# 📊 Dashboard Features

The dashboard provides:

- Real-time pressure graph
- Real-time flow graph
- Leak probability visualization
- Leak severity estimation
- System risk status
- Autonomous RL actions
- Industrial-style monitoring interface

---

# 🧠 Example AI Decisions

| Leak Severity | AI Action |
|---|---|
| 0–10% | Normal Monitoring |
| 20–40% | Reduce Pressure |
| 50–70% | Close Valve Section |
| 85%+ | Emergency Shutdown |

---

# 🔮 Future Enhancements

- Multi-pipeline network monitoring
- Real IoT sensor integration
- Kafka-based streaming
- SCADA integration
- Transformer-based forecasting
- Predictive maintenance analytics
- Cloud deployment
- Edge AI inference
- Multi-agent reinforcement learning

---

# 📌 Use Cases

- Oil & Gas Pipeline Monitoring
- Industrial IoT Safety Systems
- Leak Detection & Prevention
- Smart Infrastructure Monitoring
- Autonomous Industrial Control Systems
- AI-based Predictive Maintenance

---

# 👨‍💻 Author

Developed as an advanced AI + Deep Learning + Reinforcement Learning industrial monitoring system prototype.
