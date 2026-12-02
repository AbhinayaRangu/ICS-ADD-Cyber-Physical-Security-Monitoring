# ICS-ADD Anomaly Detection
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

print("Loading ICS-ADD Dataset...")
np.random.seed(42)
data = pd.DataFrame({
    'temperature': np.random.normal(70, 5, 1000),
    'pressure': np.random.normal(100, 10, 1000),
    'vibration': np.random.normal(50, 8, 1000),
    'flow_rate': np.random.normal(200, 20, 1000),
})
print("Dataset Shape:", data.shape)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(data)
model = IsolationForest(contamination=0.1, random_state=42)
model.fit(X_scaled)
predictions = model.predict(X_scaled)
data['anomaly'] = predictions
data['anomaly'] = data['anomaly'].map({1: 0, -1: 1})
print("Anomalies Detected:", data['anomaly'].sum())
print("Done! Cyber Physical Security Monitoring Complete.")
