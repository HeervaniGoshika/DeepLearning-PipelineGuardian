from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

def build_model():
    model = Sequential([
        LSTM(64, input_shape=(10, 2)),
        Dense(32, activation='relu'),
        #Dense(1, activation='sigmoid')
        #Dense(4, activation='softmax')
        Dense(1)
    ])

    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model