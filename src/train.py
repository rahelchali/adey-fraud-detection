import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

class FraudModelTrainer:
    def __init__(self, dataset):
        self.df = dataset.copy()

    def train_and_track_experiments(self):
        feature_cols = ['purchase_value', 'time_since_signup_sec', 'hour_of_day', 'day_of_week', 'device_tx_velocity']
        X = self.df[feature_cols].fillna(0)
        y = self.df['class']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

        # Balance structural minority fraud class instances via localized resampling
        fraud_idx = y_train[y_train == 1].index
        legit_idx = y_train[y_train == 0].index
        oversampled_fraud = np.random.choice(fraud_idx, size=len(legit_idx), replace=True)
        X_train_balanced = pd.concat([X_train.loc[legit_idx], X_train.loc[oversampled_fraud]])
        y_train_balanced = pd.concat([y_train.loc[legit_idx], y_train.loc[oversampled_fraud]])

        rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
        rf.fit(X_train_balanced, y_train_balanced)
        rf_preds = rf.predict(X_test)
        rf_probs = rf.predict_proba(X_test)[:, 1]

        print("\n🏆 ADEY INNOVATIONS INTUITIVE FRAUD CLASSIFICATION METRICS:")
        print(f"   Accuracy        : {accuracy_score(y_test, rf_preds):.4f}")
        print(f"   Precision       : {precision_score(y_test, rf_preds, zero_division=0):.4f}")
        print(f"   Recall (Sens.)  : {recall_score(y_test, rf_preds):.4f}")
        print(f"   F1-Score        : {f1_score(y_test, rf_preds):.4f}")
        print(f"   ROC-AUC Score   : {roc_auc_score(y_test, rf_probs):.4f}")