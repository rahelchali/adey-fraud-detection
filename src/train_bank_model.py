import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, f1_score, roc_auc_score

class BankFraudTrainer:
    def __init__(self, df):
        self.df = df.copy()

    def execute_bank_pipeline(self):
        """Processes anonymized PCA banking records and tracks imbalanced fraud vectors."""
        # V1-V28 are the anonymized PCA features, alongside Time and Amount
        features = [col for col in self.df.columns if col not in ['Class', 'Target']]
        X = self.df[features].fillna(0)
        y = self.df['Class'] if 'Class' in self.df.columns else self.df['class']
        
        # Enforce resampling strictly on the training set partition only
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
        
        fraud_idx = y_train[y_train == 1].index
        legit_idx = y_train[y_train == 0].index
        oversampled_fraud = np.random.choice(fraud_idx, size=len(legit_idx), replace=True)
        
        X_train_balanced = pd.concat([X_train.loc[legit_idx], X_train.loc[oversampled_fraud]])
        y_train_balanced = pd.concat([y_train.loc[legit_idx], y_train.loc[oversampled_fraud]])
        
        print("\n⚡ Training Independent Bank Credit Card Fraud Model (Gradient Boosting)...")
        gb = GradientBoostingClassifier(n_estimators=50, max_depth=5, random_state=42)
        gb.fit(X_train_balanced, y_train_balanced)
        
        preds = gb.predict(X_test)
        probs = gb.predict_proba(X_test)[:, 1]
        
        print("\n💳 BANK CREDIT CARD PERFORMANCE MATRIX RESULTS:")
        print(f"   F1-Score (Primary Metric) : {f1_score(y_test, preds):.4f}")
        print(f"   ROC-AUC Score              : {roc_auc_score(y_test, probs):.4f}")
        return gb, X_test