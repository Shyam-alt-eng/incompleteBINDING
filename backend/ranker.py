import pandas as pd
import numpy as np
import xgboost as xgb
import tensorflow as tf
import joblib
import os
from ml_pipeline.features import get_morgan_fingerprint, get_protein_features

class DTARanker:
    def __init__(self, models_dir='models'):
        self.models_dir = models_dir
        self.xgb_model = None
        self.ann_model = None
        self.scaler = None
        self.load_models()

    def load_models(self):
        """Load trained models from the models directory."""
        xgb_path = os.path.join(self.models_dir, 'xgboost_model.json')
        ann_path = os.path.join(self.models_dir, 'ann_model.h5')
        scaler_path = os.path.join(self.models_dir, 'scaler.pkl')

        print("Searching for models...")
        
        if os.path.exists(xgb_path):
            self.xgb_model = xgb.XGBRegressor()
            self.xgb_model.load_model(xgb_path)
            print("✅ Loaded XGBoost model.")

        if os.path.exists(ann_path):
            # Load without compiling to avoid 'keras.metrics.mse' deserialization errors
            self.ann_model = tf.keras.models.load_model(ann_path, compile=False)
            print("✅ Loaded ANN model.")

        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
            print("✅ Loaded Scaler.")

    def is_ready(self):
        return self.xgb_model is not None and self.ann_model is not None and self.scaler is not None

    def predict_pKd(self, protein_seq, drug_smiles, model_type='ensemble'):
        """Predict pKd for a single drug-target pair."""
        if not self.is_ready():
            return None

        # Extract features (now matching 512-bit logic)
        fp = get_morgan_fingerprint(drug_smiles)
        prot_feat = get_protein_features(protein_seq)
        X = np.hstack([fp, prot_feat]).reshape(1, -1)

        # 1. XGBoost Prediction
        pred_xgb = self.xgb_model.predict(X)[0]

        # 2. ANN Prediction
        X_scaled = self.scaler.transform(X)
        pred_ann = self.ann_model.predict(X_scaled, verbose=0)[0][0]

        if model_type == 'xgboost':
            return pred_xgb
        elif model_type == 'ann':
            return pred_ann
        else: # Ensemble
            return (pred_xgb + pred_ann) / 2

    def rank_drugs(self, protein_seq, drug_df, top_n=10, model_type='ensemble'):
        """Rank drugs and return pKd and raw Kd values."""
        if not self.is_ready():
            return None

        results = []
        prot_feat = get_protein_features(protein_seq)
        
        # We can optimize this by batching
        for _, row in drug_df.iterrows():
            smiles = row['Canonical_SMILES']
            fp = get_morgan_fingerprint(smiles)
            X = np.hstack([fp, prot_feat]).reshape(1, -1)

            # xgb
            p_xgb = self.xgb_model.predict(X)[0]
            # ann
            X_scaled = self.scaler.transform(X)
            p_ann = self.ann_model.predict(X_scaled, verbose=0)[0][0]
            
            # Select final pKd based on model_type
            if model_type == 'xgboost':
                final_pkd = p_xgb
            elif model_type == 'ann':
                final_pkd = p_ann
            else:
                final_pkd = (p_xgb + p_ann) / 2
            
            # Convert pKd to Kd (dissociation constant)
            # pKd = -log10(Kd) => Kd = 10^-pKd
            kd_value = 10**(-final_pkd)

            results.append({
                'Drug_Index': row.get('Drug_Index', 'N/A'),
                'Drug_Name': row.get('CID', 'N/A'),
                'SMILES': smiles,
                'pKd (Predicted)': round(final_pkd, 4),
                'Affinity (Kd)': f"{kd_value:.2e}"
            })

        # Sort by pKd descending (higher pKd = stronger binding)
        ranked_df = pd.DataFrame(results).sort_values(by='pKd (Predicted)', ascending=False)
        return ranked_df.head(top_n)

if __name__ == "__main__":
    ranker = DTARanker()
    if ranker.is_ready():
        print("Ranker is ready.")
    else:
        print("Ranker models not found. Please move them from Colab to 'models/' folder.")
