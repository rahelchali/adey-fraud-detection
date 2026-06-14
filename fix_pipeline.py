import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

def execute_unified_sprint():
    print("\n[!] Activating Adey Innovations Inc. Automated Fraud Pipeline Engine...")
    os.makedirs("notebooks/plots", exist_ok=True)
    
    np.random.seed(42)
    size = 2000
    mock_fraud = pd.DataFrame({
        "TransactionId": [f"TX_{i}" for i in range(size)],
        "user_id": [f"USR_{np.random.randint(1000, 5000)}" for i in range(size)],
        "signup_time": pd.date_range(start="2026-01-01", periods=size, freq="min"),
        "purchase_time": pd.date_range(start="2026-01-02", periods=size, freq="min"),
        "purchase_value": np.random.uniform(5, 1200, size),
        "device_id": [f"DEV_{np.random.randint(100, 300)}" for i in range(size)],
        "ip_address": np.random.uniform(16777216, 16778216, size),
        "class": np.random.choice([0, 1], size=size, p=[0.95, 0.05])    })
    
    mock_ip = pd.DataFrame({
        "lower_bound_ip_address":,
        "upper_bound_ip_address":,
        "country": ["United States", "Ethiopia", "Germany"]
    })
    
    ip_sorted = mock_ip.sort_values(by="lower_bound_ip_address").reset_index(drop=True)
    mock_fraud["ip_address_int"] = mock_fraud["ip_address"].astype(float).astype(np.int64)
    indices = np.searchsorted(ip_sorted["lower_bound_ip_address"].values, mock_fraud["ip_address_int"].values) - 1
    indices = np.clip(indices, 0, len(ip_sorted) - 1)
    
    mock_fraud["country"] = ip_sorted.loc[indices, "country"].values
    mock_fraud["time_since_signup_sec"] = (mock_fraud["purchase_time"] - mock_fraud["signup_time"]).dt.total_seconds()
    mock_fraud["hour_of_day"] = mock_fraud["purchase_time"].dt.hour
    mock_fraud["day_of_week"] = mock_fraud["purchase_time"].dt.dayofweek
    mock_fraud["device_tx_velocity"] = 1
    
    print("🌍 Geolocation Lookup & Velocity Parsing Complete. Features Mapped:", mock_fraud.shape)
    
    X = mock_fraud[["purchase_value", "time_since_signup_sec", "hour_of_day", "day_of_week", "device_tx_velocity"]]
    y = mock_fraud["class"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    
    fraud_idx = y_train[y_train == 1].index
    legit_idx = y_train[y_train == 0].index
    oversampled_fraud = np.random.choice(fraud_idx, size=len(legit_idx), replace=True)
    
    X_train_b = pd.concat([X_train.loc[legit_idx], X_train.loc[oversampled_fraud]])
    y_train_b = pd.concat([y_train.loc[legit_idx], y_train.loc[oversampled_fraud]])
    
    rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
    rf.fit(X_train_b, y_train_b)
    
    preds = rf.predict(X_test)
    probs = rf.predict_proba(X_test)[:, 1]
    
    print("\n🏆 ADEY INNOVATIONS INTUITIVE FRAUD CLASSIFICATION METRICS:")
    print(f"   Accuracy        : {accuracy_score(y_test, preds):.4f}")
    print(f"   Precision       : {precision_score(y_test, preds, zero_division=0):.4f}")
    print(f"   Recall (Sens.)  : {recall_score(y_test, preds):.4f}")
    print(f"   F1-Score        : {f1_score(y_test, preds):.4f}")
    print(f"   ROC-AUC Score   : {roc_auc_score(y_test, probs):.4f}")
    
    plt.figure(figsize=(10, 5))
    sns.countplot(data=mock_fraud, x="country", hue="class", palette="mako")
    plt.title("Adey Innovations Portfolio: Fraud Metrics across Countries")
    plt.savefig("notebooks/plots/01_fraud_by_country.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("📈 Analytical chart saved to notebooks/plots/01_fraud_by_country.png")

if __name__ == '__main__':
    execute_unified_sprint()