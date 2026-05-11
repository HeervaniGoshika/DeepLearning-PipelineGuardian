from data.simulate_data import generate_data
from utils.preprocessing import create_sequences
from models.lstm_model import build_model

# LSTM TRAINING

print("Generating data...")

df = generate_data()

data = df.values

X, y = create_sequences(data)

print("Building LSTM model...")

model = build_model()

print("Training LSTM...")

model.fit(X, y, epochs=5, batch_size=32)

model.save("models_saved/lstm_model.keras")

print("LSTM model saved!")