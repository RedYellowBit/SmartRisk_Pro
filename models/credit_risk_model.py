import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, brier_score_loss
from datetime import datetime
from models.model_registry import ModelRegistry, ModelMetadata

class CreditRiskModel:
    def __init__(self, registry: ModelRegistry = None):
        self.model = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')
        self.scaler = None  # only legacy registry entries use a separate scaler
        self.calibrated_model = None
        self.is_trained = False
        self.version = None
        self.registry = registry or ModelRegistry()
        self.features = ['income', 'credit_score', 'employment_years', 'debt_to_income', 'loan_amount']
    
    def generate_dummy_data(self, n_samples=200):
        np.random.seed(42)
        
        credit_scores = np.random.choice(
            [np.random.normal(720, 50), np.random.normal(650, 60), np.random.normal(580, 70)],
            size=n_samples
        )
        credit_scores = np.clip(credit_scores, 300, 850).astype(int)
        
        income = np.random.lognormal(np.log(60000), 0.5, n_samples)
        employment_years = np.random.gamma(3, 3, n_samples).astype(int)
        employment_years = np.clip(employment_years, 0, 40)
        
        loan_amount = income * np.random.uniform(0.5, 3.5, n_samples)
        debt_to_income = np.random.beta(2, 5, n_samples) * 0.6
        
        collateral_value = loan_amount * np.random.uniform(0.8, 1.5, n_samples)
        undrawn_commitment = loan_amount * np.random.uniform(0, 0.5, n_samples)
        
        logit = (
            -5.0 +
            (750 - credit_scores) / 100 * 0.8 +
            debt_to_income * 3.0 +
            np.log(loan_amount / income) * 0.5 -
            employment_years / 20 * 0.3 +
            np.random.normal(0, 0.5, n_samples)
        )
        default_prob = 1 / (1 + np.exp(-logit))
        default_flag = (default_prob > np.random.uniform(0, 1, n_samples)).astype(int)
        
        ltv = loan_amount / collateral_value
        base_lgd = 0.45
        lgd = base_lgd + (ltv - 0.8) * 0.3 + np.random.normal(0, 0.05, n_samples)
        lgd = np.clip(lgd, 0.15, 0.85)
        
        downturn_lgd = lgd * 1.15
        downturn_lgd = np.clip(downturn_lgd, 0.20, 0.95)
        
        data = {
            'customer_id': [f'CUST{i:04d}' for i in range(1, n_samples + 1)],
            'loan_amount': loan_amount,
            'income': income,
            'credit_score': credit_scores,
            'employment_years': employment_years,
            'debt_to_income': debt_to_income,
            'lgd': lgd,
            'downturn_lgd': downturn_lgd,
            'ead': loan_amount,
            'undrawn_commitment': undrawn_commitment,
            'collateral_value': collateral_value,
            'default_flag': default_flag
        }
        
        return pd.DataFrame(data)
    
    def train(self, df, test_size=0.3):
        X = df[self.features]
        y = df['default_flag']
        
        if len(df) < 50:
            raise ValueError(f"Insufficient training data: {len(df)} samples (minimum 50 required)")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Fit a fresh scaler inside each calibration and CV training fold.
        pipeline = make_pipeline(StandardScaler(), self.model)
        self.calibrated_model = CalibratedClassifierCV(pipeline, method="isotonic", cv=3)
        self.calibrated_model.fit(X_train, y_train)
        self.scaler = None
        y_pred_proba = self.calibrated_model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_pred_proba)
        brier = brier_score_loss(y_test, y_pred_proba)
        
        cv_scores = cross_val_score(
            pipeline, X_train, y_train, cv=5, scoring='roc_auc'
        )
        
        self.is_trained = True
        self.version = f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        metadata = ModelMetadata(
            version=self.version,
            created_at=datetime.now(),
            training_samples=len(X_train),
            features=self.features,
            performance_metrics={
                'auc': float(auc),
                'brier_score': float(brier),
                'cv_auc_mean': float(cv_scores.mean()),
                'cv_auc_std': float(cv_scores.std())
            },
            model_hash=""
        )
        
        self.registry.save_model(self.calibrated_model, self.scaler, metadata)
        
        return {
            'auc': auc,
            'brier_score': brier,
            'cv_auc_mean': cv_scores.mean(),
            'cv_auc_std': cv_scores.std(),
            'version': self.version
        }
    
    def predict_pd(self, df):
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        
        X = df[self.features]
        X_scaled = self.scaler.transform(X) if self.scaler is not None else X
        
        model_to_use = self.calibrated_model if self.calibrated_model else self.model
        pd_values = model_to_use.predict_proba(X_scaled)[:, 1]
        
        pd_values = np.clip(pd_values, 0.0001, 0.9999)
        
        return pd_values
    
    def load_version(self, version: str):
        result = self.registry.load_model(version)
        if not result:
            raise ValueError(f"Model version {version} not found")
        
        self.calibrated_model, self.scaler, metadata = result
        self.is_trained = True
        self.version = version
        return metadata
    
    def calculate_expected_loss(self, pd, lgd, ead):
        return pd * lgd * ead
