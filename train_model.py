import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import pickle
import os

def prepare_data(df, country, lookback=5):
    """
    Prepare time series data for LSTM model.
    """
    country_data = df[df['Country'] == country].sort_values('Year')
    emissions = country_data['CO2_Emission'].values.reshape(-1, 1)
    
    scaler = MinMaxScaler(feature_range=(0, 1))
    emissions_scaled = scaler.fit_transform(emissions)
    
    X, y = [], []
    for i in range(lookback, len(emissions_scaled)):
        X.append(emissions_scaled[i-lookback:i, 0])
        y.append(emissions_scaled[i, 0])
    
    X, y = np.array(X), np.array(y)
    X = X.reshape(X.shape[0], X.shape[1], 1)
    
    return X, y, scaler, emissions

def create_lstm_model(lookback=5):
    """
    Create LSTM model for CO2 emission prediction.
    """
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(lookback, 1)),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1)
    ])
    
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

def train_model_for_country(df, country, lookback=5):
    """
    Train LSTM model for a specific country.
    """
    X, y, scaler, original_emissions = prepare_data(df, country, lookback)
    
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    model = create_lstm_model(lookback)
    
    early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    
    history = model.fit(
        X_train, y_train,
        epochs=100,
        batch_size=4,
        validation_data=(X_test, y_test),
        callbacks=[early_stopping],
        verbose=0
    )
    
    return model, scaler, original_emissions

def predict_future(model, scaler, last_sequence, years_ahead=3):
    """
    Predict future CO2 emissions.
    """
    predictions = []
    current_sequence = last_sequence.copy()
    
    for _ in range(years_ahead):
        current_sequence_scaled = scaler.transform(current_sequence.reshape(-1, 1))
        current_sequence_scaled = current_sequence_scaled.reshape(1, len(current_sequence), 1)
        
        next_pred_scaled = model.predict(current_sequence_scaled, verbose=0)
        next_pred = scaler.inverse_transform(next_pred_scaled)[0, 0]
        
        predictions.append(next_pred)
        current_sequence = np.append(current_sequence[1:], next_pred)
    
    return predictions

def train_all_models():
    """
    Train models for all countries and save them.
    """
    if not os.path.exists('co2_emissions_data.csv'):
        print("Generating dataset...")
        from data_generator import generate_co2_data
        df = generate_co2_data()
        df.to_csv('co2_emissions_data.csv', index=False)
    else:
        df = pd.read_csv('co2_emissions_data.csv')
    
    countries = df['Country'].unique()
    lookback = 5
    
    models_dict = {}
    scalers_dict = {}
    predictions_dict = {}
    
    os.makedirs('models', exist_ok=True)
    
    print("Training models for all countries...")
    for country in countries:
        print(f"Training model for {country}...")
        model, scaler, original_emissions = train_model_for_country(df, country, lookback)
        
        last_sequence = original_emissions[-lookback:]
        future_predictions = predict_future(model, scaler, last_sequence, years_ahead=3)
        
        model.save(f'models/lstm_{country.replace(" ", "_")}.keras')
        
        with open(f'models/scaler_{country.replace(" ", "_")}.pkl', 'wb') as f:
            pickle.dump(scaler, f)
        
        predictions_dict[country] = future_predictions
    
    with open('models/predictions.pkl', 'wb') as f:
        pickle.dump(predictions_dict, f)
    
    print("\nAll models trained and saved successfully!")
    print(f"Models saved in 'models/' directory")
    
    return predictions_dict

if __name__ == '__main__':
    predictions = train_all_models()
    print("\nSample predictions (2024-2026):")
    for country, preds in list(predictions.items())[:3]:
        print(f"{country}: {[round(p, 2) for p in preds]}")
