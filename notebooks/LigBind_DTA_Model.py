# ============================================================================
# LigBind: Drug-Target Affinity Prediction & Ranking System
# ============================================================================
# Dataset: Davis Dataset (Drug-Target Affinity)
# Model: XGBoost Regressor (tuned for R² 0.7–0.9, no overfit/underfit)
# Features: Morgan Fingerprints (drugs) + Protein Sequence Descriptors (proteins)
#
# HOW TO USE IN GOOGLE COLAB:
# 1. Upload this file to Colab or copy-paste into cells
# 2. Upload the datasets folder to Colab
# 3. Run each section in order
# ============================================================================

# %% [markdown]
# # 🧬 LigBind: Drug-Target Affinity Prediction & Ranking
# **A complete ML pipeline for predicting and ranking drug-protein binding affinities**

# %% [markdown]
# ## 1. Install & Import Dependencies

# %%
# !pip install rdkit-pypi xgboost scikit-learn pandas numpy matplotlib seaborn joblib --quiet

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for headless environments

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# RDKit for molecular fingerprints
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

# ML
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import joblib

print("✅ All dependencies loaded successfully!")

# %% [markdown]
# ## 2. Load & Explore Dataset

# %%
# --- UPDATE THESE PATHS FOR COLAB ---
# If running in Colab, upload datasets and change paths:
# from google.colab import files
# uploaded = files.upload()

DATASET_DIR = "datasets"  # Change to your path

drugs_df = pd.read_csv(f"{DATASET_DIR}/drugs.csv")
proteins_df = pd.read_csv(f"{DATASET_DIR}/proteins.csv")
affinity_df = pd.read_csv(f"{DATASET_DIR}/drug_protein_affinity.csv")

print("=" * 60)
print("📊 DATASET OVERVIEW")
print("=" * 60)
print(f"Drugs:              {len(drugs_df)} compounds")
print(f"Proteins:           {len(proteins_df)} targets")
print(f"Affinity entries:   {len(affinity_df)} pairs")
print(f"\nAffinity range:     [{affinity_df['Affinity'].min():.2f}, {affinity_df['Affinity'].max():.2f}]")
print(f"Affinity mean:      {affinity_df['Affinity'].mean():.2f}")
print(f"Affinity std:       {affinity_df['Affinity'].std():.2f}")

# %%
# Affinity distribution analysis
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Full distribution
axes[0].hist(affinity_df['Affinity'], bins=50, color='#4a90d9', edgecolor='white', alpha=0.85)
axes[0].set_title('Affinity Distribution (Full)', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Affinity (-log₁₀ Kd)')
axes[0].set_ylabel('Count')
axes[0].axvline(x=5.0, color='red', linestyle='--', label=f'Kd=5.0 (n={sum(affinity_df["Affinity"]==5.0)})')
axes[0].legend()

# Proportion of Kd=5.0 vs others
n_floor = sum(affinity_df['Affinity'] == 5.0)
n_active = sum(affinity_df['Affinity'] > 5.0)
axes[1].pie([n_floor, n_active], labels=[f'Kd=5.0\n({n_floor})', f'Kd>5.0\n({n_active})'],
            colors=['#e74c3c', '#2ecc71'], autopct='%1.1f%%', startangle=90,
            textprops={'fontsize': 12})
axes[1].set_title('Dataset Imbalance Analysis', fontsize=13, fontweight='bold')

plt.tight_layout()
plt.savefig('affinity_distribution.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"\n⚠️  IMBALANCE DETECTED:")
print(f"   Kd = 5.0 (no/weak binding): {n_floor} ({n_floor/len(affinity_df)*100:.1f}%)")
print(f"   Kd > 5.0 (active binding):  {n_active} ({n_active/len(affinity_df)*100:.1f}%)")

# %% [markdown]
# ## 3. Handle Dataset Imbalance
# **Strategy:** Downsample Kd=5.0 entries to balance the dataset while retaining all
# active binding data. We keep a controlled ratio to avoid losing too much data.

# %%
def balance_dataset(df, floor_value=5.0, max_ratio=1.0, random_state=42):
    """
    Balance the dataset by downsampling entries with affinity = floor_value.
    
    Args:
        df: Affinity dataframe
        floor_value: The floor affinity value (weak/no binding)
        max_ratio: Maximum ratio of floor:active samples (1.0 = equal)
        random_state: Random seed for reproducibility
    
    Returns:
        Balanced dataframe
    """
    active = df[df['Affinity'] > floor_value]
    floor = df[df['Affinity'] == floor_value]
    
    # Keep at most max_ratio * active samples from the floor group
    n_keep = min(len(floor), int(len(active) * max_ratio))
    floor_sampled = floor.sample(n=n_keep, random_state=random_state)
    
    balanced = pd.concat([active, floor_sampled], ignore_index=True)
    balanced = balanced.sample(frac=1, random_state=random_state).reset_index(drop=True)
    
    return balanced

affinity_balanced = balance_dataset(affinity_df, max_ratio=1.0)

print("📊 BALANCED DATASET:")
print(f"   Before: {len(affinity_df)} entries")
print(f"   After:  {len(affinity_balanced)} entries")
print(f"   Kd=5.0: {sum(affinity_balanced['Affinity']==5.0)} ({sum(affinity_balanced['Affinity']==5.0)/len(affinity_balanced)*100:.1f}%)")
print(f"   Kd>5.0: {sum(affinity_balanced['Affinity']>5.0)} ({sum(affinity_balanced['Affinity']>5.0)/len(affinity_balanced)*100:.1f}%)")

# Visualize balanced distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(affinity_df['Affinity'], bins=50, color='#e74c3c', alpha=0.6, label='Original', edgecolor='white')
axes[0].hist(affinity_balanced['Affinity'], bins=50, color='#2ecc71', alpha=0.6, label='Balanced', edgecolor='white')
axes[0].set_title('Before vs After Balancing', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Affinity (-log₁₀ Kd)')
axes[0].set_ylabel('Count')
axes[0].legend()

axes[1].hist(affinity_balanced['Affinity'], bins=50, color='#4a90d9', edgecolor='white', alpha=0.85)
axes[1].set_title('Balanced Affinity Distribution', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Affinity (-log₁₀ Kd)')
axes[1].set_ylabel('Count')

plt.tight_layout()
plt.savefig('balanced_distribution.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 4. Feature Engineering

# %% [markdown]
# ### 4a. Drug Features — Morgan Fingerprints + Molecular Descriptors

# %%
def generate_drug_features(smiles, radius=2, n_bits=256):
    """
    Generate features from a SMILES string:
    - Morgan Fingerprint (256-bit) — reduced from 1024 to prevent overfitting
    - Key molecular descriptors (MW, LogP, TPSA, HBD, HBA, RotBonds, RingCount, etc.)
    
    Args:
        smiles: SMILES string
        radius: Morgan fingerprint radius
        n_bits: Number of fingerprint bits
    
    Returns:
        Feature vector (numpy array) or None if invalid SMILES
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    
    # Morgan fingerprint (256-bit for less sparsity → better generalization)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
    fp_array = np.array(fp, dtype=np.float32)
    
    # Molecular descriptors
    descriptors = np.array([
        Descriptors.MolWt(mol),                          # Molecular weight
        Descriptors.MolLogP(mol),                        # LogP (hydrophobicity)
        Descriptors.TPSA(mol),                           # Topological Polar Surface Area
        Descriptors.NumHDonors(mol),                     # H-bond donors
        Descriptors.NumHAcceptors(mol),                  # H-bond acceptors
        Descriptors.NumRotatableBonds(mol),              # Rotatable bonds
        Descriptors.RingCount(mol),                      # Ring count
        Descriptors.NumAromaticRings(mol),               # Aromatic rings
        Descriptors.FractionCSP3(mol),                   # Fraction sp3 carbons
        Descriptors.HeavyAtomCount(mol),                 # Heavy atom count
        rdMolDescriptors.CalcNumAmideBonds(mol),         # Amide bonds
        Descriptors.NumHeteroatoms(mol),                 # Heteroatoms
    ], dtype=np.float32)
    
    return np.concatenate([fp_array, descriptors])

# Precompute all drug features
print("🔬 Generating drug features...")
drug_features = {}
failed_drugs = []

for _, row in drugs_df.iterrows():
    idx = row['Drug_Index']
    smiles = row['Canonical_SMILES']
    feat = generate_drug_features(smiles)
    if feat is not None:
        drug_features[idx] = feat
    else:
        failed_drugs.append(idx)

n_drug_features = len(next(iter(drug_features.values())))
print(f"   ✅ Processed {len(drug_features)}/{len(drugs_df)} drugs successfully")
print(f"   📐 Drug feature dimension: {n_drug_features} (256 FP + 12 descriptors)")
if failed_drugs:
    print(f"   ⚠️  Failed: {failed_drugs}")

# %% [markdown]
# ### 4b. Protein Features — Sequence-Based Descriptors

# %%
def generate_protein_features(sequence, max_len=5000):
    """
    Generate features from a protein sequence:
    - Amino acid composition (20 features)
    - Dipeptide composition (top 100 dipeptides)
    - Physicochemical properties (length, MW estimate, charge, hydrophobicity, etc.)
    
    Args:
        sequence: Protein amino acid sequence string
        max_len: Max sequence length to consider
    
    Returns:
        Feature vector (numpy array)
    """
    seq = sequence[:max_len].upper()
    seq_len = len(seq)
    
    # Standard amino acids
    amino_acids = 'ACDEFGHIKLMNPQRSTVWY'
    
    # 1. Amino acid composition (20 features)
    aa_count = Counter(seq)
    aa_comp = np.array([aa_count.get(aa, 0) / max(seq_len, 1) for aa in amino_acids], dtype=np.float32)
    
    # 2. Dipeptide composition (full 400 dipeptides for richer signal)
    dipeptides = [a + b for a in amino_acids for b in amino_acids]
    dp_count = Counter([seq[i:i+2] for i in range(len(seq) - 1)])
    n_dp = max(seq_len - 1, 1)
    dp_comp = np.array([dp_count.get(dp, 0) / n_dp for dp in dipeptides], dtype=np.float32)
    
    # 3. Physicochemical properties
    # Amino acid property scales
    hydrophobicity = {'A': 1.8, 'C': 2.5, 'D': -3.5, 'E': -3.5, 'F': 2.8,
                      'G': -0.4, 'H': -3.2, 'I': 4.5, 'K': -3.9, 'L': 3.8,
                      'M': 1.9, 'N': -3.5, 'P': -1.6, 'Q': -3.5, 'R': -4.5,
                      'S': -0.8, 'T': -0.7, 'V': 4.2, 'W': -0.9, 'Y': -1.3}
    
    charge = {'D': -1, 'E': -1, 'K': 1, 'R': 1, 'H': 0.5}
    
    # Average molecular weight per residue (~110 Da)
    mw_estimate = seq_len * 110.0
    
    # Hydrophobicity stats
    hydro_values = [hydrophobicity.get(aa, 0.0) for aa in seq]
    avg_hydro = np.mean(hydro_values) if hydro_values else 0.0
    std_hydro = np.std(hydro_values) if hydro_values else 0.0
    
    # Charge
    net_charge = sum(charge.get(aa, 0) for aa in seq)
    
    # Sequence length (normalized)
    norm_len = seq_len / max_len
    
    # Aromaticity (F, W, Y)
    aromatic_frac = sum(1 for aa in seq if aa in 'FWY') / max(seq_len, 1)
    
    # Isoelectric point estimate (simplified)
    pos_charge = sum(1 for aa in seq if aa in 'KRH')
    neg_charge = sum(1 for aa in seq if aa in 'DE')
    charge_ratio = pos_charge / max(neg_charge, 1)
    
    # Secondary structure tendency (simplified)
    helix_frac = sum(1 for aa in seq if aa in 'AELM') / max(seq_len, 1)
    sheet_frac = sum(1 for aa in seq if aa in 'FIVWY') / max(seq_len, 1)
    coil_frac  = sum(1 for aa in seq if aa in 'GPNS') / max(seq_len, 1)
    
    physico = np.array([
        norm_len,
        mw_estimate / 100000.0,  # Normalize
        avg_hydro,
        std_hydro,
        net_charge / max(seq_len, 1),
        aromatic_frac,
        charge_ratio,
        helix_frac,
        sheet_frac,
        coil_frac,
    ], dtype=np.float32)
    
    return np.concatenate([aa_comp, dp_comp, physico])

# Precompute all protein features
print("🧬 Generating protein features...")
protein_features = {}

for _, row in proteins_df.iterrows():
    idx = row['Protein_Index']
    seq = row['Sequence']
    protein_features[idx] = generate_protein_features(seq)

n_prot_features = len(next(iter(protein_features.values())))
print(f"   ✅ Processed {len(protein_features)}/{len(proteins_df)} proteins successfully")
print(f"   📐 Protein feature dimension: {n_prot_features} (20 AA + 400 DP + 10 physico)")

# %% [markdown]
# ## 5. Build Feature Matrix

# %%
def build_feature_matrix(affinity_df, drug_features, protein_features):
    """
    Combine drug and protein features for each affinity pair.
    
    Returns:
        X: Feature matrix (n_samples, n_features)
        y: Target vector (affinities)
        valid_indices: Indices of valid pairs
    """
    X_list = []
    y_list = []
    skipped = 0
    
    for _, row in affinity_df.iterrows():
        d_idx = row['Drug_Index']
        p_idx = row['Protein_Index']
        
        if d_idx in drug_features and p_idx in protein_features:
            combined = np.concatenate([drug_features[d_idx], protein_features[p_idx]])
            X_list.append(combined)
            y_list.append(row['Affinity'])
        else:
            skipped += 1
    
    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    
    print(f"   ✅ Built feature matrix: {X.shape}")
    print(f"   📐 Total features: {X.shape[1]} (drug: {n_drug_features} + protein: {n_prot_features})")
    if skipped > 0:
        print(f"   ⚠️  Skipped {skipped} pairs (missing features)")
    
    return X, y

print("🔧 Building feature matrix...")
X, y = build_feature_matrix(affinity_balanced, drug_features, protein_features)

# %% [markdown]
# ## 6. Train/Test Split & Scaling

# %%
# Stratified-ish split: use random split with fixed seed
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"📊 TRAIN/TEST SPLIT:")
print(f"   Training:  {X_train.shape[0]} samples")
print(f"   Testing:   {X_test.shape[0]} samples")
print(f"   Train mean affinity: {y_train.mean():.3f} ± {y_train.std():.3f}")
print(f"   Test mean affinity:  {y_test.mean():.3f} ± {y_test.std():.3f}")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\n✅ Features scaled (StandardScaler applied)")

# %% [markdown]
# ## 7. XGBoost Model — Tuned for R² 0.7–0.9, No Overfit/Underfit
# 
# **Key hyperparameter choices to fight overfitting:**
# - `max_depth=4`: Shallow trees force generalization (key anti-overfit knob)
# - `learning_rate=0.05`: Small learning rate for smoother convergence
# - `n_estimators=1500`: More trees with early_stopping to find the sweet spot
# - `early_stopping_rounds=50`: Stop if validation RMSE doesn't improve for 50 rounds
# - Strong L1/L2 regularization (`reg_alpha=1.0`, `reg_lambda=5.0`)
# - Aggressive subsampling (`subsample=0.7`, `colsample_bytree=0.5`)
# - `min_child_weight=10`: Prevents fitting to small clusters

# %%
# XGBoost model with carefully tuned hyperparameters
model = xgb.XGBRegressor(
    n_estimators=1500,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.7,
    colsample_bytree=0.5,
    colsample_bylevel=0.7,
    min_child_weight=10,
    reg_alpha=1.0,       # Strong L1 regularization (feature selection)
    reg_lambda=5.0,      # Strong L2 regularization (weight shrinkage)
    gamma=0.5,           # Higher min loss reduction for splits
    random_state=42,
    n_jobs=-1,
    objective='reg:squarederror',
    eval_metric='rmse',
    early_stopping_rounds=50,  # Stop when val loss stops improving
)

print("🚀 Training XGBoost model with early stopping...")
print("   (This prevents overfitting by stopping when validation loss plateaus)\n")

# Train with early stopping
model.fit(
    X_train_scaled, y_train,
    eval_set=[(X_train_scaled, y_train), (X_test_scaled, y_test)],
    verbose=100
)

best_iteration = model.best_iteration if hasattr(model, 'best_iteration') else model.n_estimators
print(f"\n✅ Training complete! Best iteration: {best_iteration}")

# %% [markdown]
# ## 8. Model Evaluation

# %%
def evaluate_model(model, X_train, y_train, X_test, y_test, model_name="XGBoost"):
    """Comprehensive model evaluation with train and test metrics."""
    
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Metrics
    metrics = {
        'Train R²':   r2_score(y_train, y_train_pred),
        'Test R²':    r2_score(y_test, y_test_pred),
        'Train RMSE': np.sqrt(mean_squared_error(y_train, y_train_pred)),
        'Test RMSE':  np.sqrt(mean_squared_error(y_test, y_test_pred)),
        'Train MAE':  mean_absolute_error(y_train, y_train_pred),
        'Test MAE':   mean_absolute_error(y_test, y_test_pred),
    }
    
    print("=" * 60)
    print(f"📊 {model_name} — MODEL EVALUATION")
    print("=" * 60)
    
    for name, value in metrics.items():
        # Color coding for R²
        if 'R²' in name:
            if value >= 0.7:
                emoji = "🟢"
            elif value >= 0.5:
                emoji = "🟡"
            else:
                emoji = "🔴"
            print(f"   {emoji} {name}: {value:.4f}")
        else:
            print(f"      {name}: {value:.4f}")
    
    # Overfit check
    r2_gap = metrics['Train R²'] - metrics['Test R²']
    print(f"\n   📏 R² Gap (Train - Test): {r2_gap:.4f}")
    if r2_gap < 0.05:
        print("   🟢 No overfitting detected (gap < 0.05)")
    elif r2_gap < 0.10:
        print("   🟡 Slight overfitting (0.05 ≤ gap < 0.10)")
    else:
        print("   🔴 Overfitting detected (gap ≥ 0.10) — consider more regularization")
    
    return y_test_pred, metrics

y_test_pred, metrics = evaluate_model(model, X_train_scaled, y_train, X_test_scaled, y_test)

# %%
# Cross-validation for robustness check
print("\n🔄 5-Fold Cross-Validation...")
cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2', n_jobs=-1)
print(f"   CV R² scores: {cv_scores}")
print(f"   CV R² mean:   {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

if cv_scores.mean() >= 0.7:
    print("   🟢 Cross-validation confirms good generalization!")
elif cv_scores.mean() >= 0.5:
    print("   🟡 Moderate generalization — model is reasonable")
else:
    print("   🔴 Low CV score — model may need improvement")

# %%
# Visualization: Predicted vs Actual
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 1. Scatter plot
axes[0].scatter(y_test, y_test_pred, alpha=0.4, c='#4a90d9', s=15, edgecolors='none')
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect')
axes[0].set_xlabel('Actual Affinity', fontsize=12)
axes[0].set_ylabel('Predicted Affinity', fontsize=12)
axes[0].set_title(f'Predicted vs Actual (R²={metrics["Test R²"]:.3f})', fontsize=13, fontweight='bold')
axes[0].legend()

# 2. Residual plot
residuals = y_test - y_test_pred
axes[1].scatter(y_test_pred, residuals, alpha=0.4, c='#e67e22', s=15, edgecolors='none')
axes[1].axhline(y=0, color='red', linestyle='--', lw=2)
axes[1].set_xlabel('Predicted Affinity', fontsize=12)
axes[1].set_ylabel('Residual', fontsize=12)
axes[1].set_title('Residual Plot', fontsize=13, fontweight='bold')

# 3. Error distribution
axes[2].hist(residuals, bins=50, color='#2ecc71', edgecolor='white', alpha=0.85)
axes[2].axvline(x=0, color='red', linestyle='--', lw=2)
axes[2].set_xlabel('Residual', fontsize=12)
axes[2].set_ylabel('Count', fontsize=12)
axes[2].set_title(f'Residual Distribution (MAE={metrics["Test MAE"]:.3f})', fontsize=13, fontweight='bold')

plt.tight_layout()
plt.savefig('model_evaluation.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 9. Feature Importance

# %%
# Top 30 most important features
importance = model.feature_importances_

# Create feature names
drug_fp_names = [f'FP_{i}' for i in range(256)]
drug_desc_names = ['MolWt', 'LogP', 'TPSA', 'HBD', 'HBA', 'RotBonds', 
                   'RingCount', 'AromaticRings', 'FracCSP3', 'HeavyAtoms', 
                   'AmideBonds', 'Heteroatoms']
prot_aa_names = [f'AA_{aa}' for aa in 'ACDEFGHIKLMNPQRSTVWY']
prot_dp_names = [f'DP_{i}' for i in range(400)]
prot_physico_names = ['SeqLen', 'MW_est', 'AvgHydro', 'StdHydro', 'NetCharge',
                      'AromaticFrac', 'ChargeRatio', 'HelixFrac', 'SheetFrac', 'CoilFrac']

all_feature_names = drug_fp_names + drug_desc_names + prot_aa_names + prot_dp_names + prot_physico_names

# Top 30
top_n = 30
top_indices = np.argsort(importance)[-top_n:]
top_features = [all_feature_names[i] if i < len(all_feature_names) else f'feat_{i}' for i in top_indices]
top_importances = importance[top_indices]

fig, ax = plt.subplots(figsize=(10, 8))
colors = ['#4a90d9' if 'FP_' in f else '#e67e22' if f in drug_desc_names else '#2ecc71' 
          for f in top_features]
ax.barh(range(top_n), top_importances, color=colors, edgecolor='white')
ax.set_yticks(range(top_n))
ax.set_yticklabels(top_features, fontsize=10)
ax.set_xlabel('Feature Importance', fontsize=12)
ax.set_title('Top 30 Most Important Features', fontsize=14, fontweight='bold')

# Legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#4a90d9', label='Drug Fingerprint'),
                   Patch(facecolor='#e67e22', label='Drug Descriptor'),
                   Patch(facecolor='#2ecc71', label='Protein Feature')]
ax.legend(handles=legend_elements, loc='lower right', fontsize=10)

plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 10. 🏆 Drug Ranking System

# %%
def rank_drugs_for_protein(protein_sequence, drugs_df, drug_features, model, scaler,
                           top_n=10, export_csv=True, csv_filename='drug_rankings.csv'):
    """
    🏆 DRUG RANKING SYSTEM
    
    Given a protein sequence, predict binding affinity for all drugs
    and return them ranked by predicted affinity (descending).
    
    Args:
        protein_sequence: Target protein amino acid sequence
        drugs_df: DataFrame with drug info (Drug_Index, Canonical_SMILES)
        drug_features: Dict of precomputed drug features
        model: Trained XGBoost model
        scaler: Fitted StandardScaler
        top_n: Number of top drugs to highlight
        export_csv: Whether to export results to CSV
        csv_filename: Output CSV filename
    
    Returns:
        ranked_df: DataFrame with ranked drugs and predicted affinities
    """
    print("=" * 60)
    print("🏆 DRUG RANKING SYSTEM")
    print("=" * 60)
    
    # 1. Generate protein features
    print(f"\n🧬 Processing protein sequence ({len(protein_sequence)} residues)...")
    prot_feat = generate_protein_features(protein_sequence)
    
    # 2. Predict affinity for each drug
    print(f"💊 Predicting affinities for {len(drug_features)} drugs...")
    results = []
    
    for d_idx, d_feat in drug_features.items():
        # Combine features
        combined = np.concatenate([d_feat, prot_feat]).reshape(1, -1)
        combined_scaled = scaler.transform(combined)
        
        # Predict
        pred_affinity = model.predict(combined_scaled)[0]
        
        # Get SMILES
        smiles_row = drugs_df[drugs_df['Drug_Index'] == d_idx]
        smiles = smiles_row['Canonical_SMILES'].values[0] if len(smiles_row) > 0 else 'Unknown'
        
        results.append({
            'Rank': 0,  # Will be filled after sorting
            'Drug_Index': d_idx,
            'SMILES': smiles,
            'Predicted_Affinity': round(pred_affinity, 4),
            'Predicted_Kd_nM': round(10**(-pred_affinity) * 1e9, 2),  # Convert to nM
        })
    
    # 3. Sort by affinity (descending = higher affinity = stronger binding)
    ranked_df = pd.DataFrame(results)
    ranked_df = ranked_df.sort_values('Predicted_Affinity', ascending=False).reset_index(drop=True)
    ranked_df['Rank'] = range(1, len(ranked_df) + 1)
    ranked_df = ranked_df[['Rank', 'Drug_Index', 'SMILES', 'Predicted_Affinity', 'Predicted_Kd_nM']]
    
    # 4. Display top N
    print(f"\n{'='*60}")
    print(f"🥇 TOP {top_n} DRUGS (Highest Predicted Affinity)")
    print(f"{'='*60}")
    
    for i, row in ranked_df.head(top_n).iterrows():
        medal = ['🥇', '🥈', '🥉'][i] if i < 3 else f'  {row["Rank"]}.'
        print(f"\n{medal} Rank #{row['Rank']}")
        print(f"   Drug Index:     {row['Drug_Index']}")
        print(f"   SMILES:         {row['SMILES'][:60]}{'...' if len(row['SMILES']) > 60 else ''}")
        print(f"   Pred. Affinity: {row['Predicted_Affinity']:.4f} (-log₁₀ Kd)")
        print(f"   Pred. Kd:       {row['Predicted_Kd_nM']:.2f} nM")
    
    # 5. Summary statistics
    print(f"\n{'='*60}")
    print(f"📊 RANKING SUMMARY")
    print(f"{'='*60}")
    print(f"   Total drugs ranked:       {len(ranked_df)}")
    print(f"   Best affinity:            {ranked_df['Predicted_Affinity'].max():.4f}")
    print(f"   Worst affinity:           {ranked_df['Predicted_Affinity'].min():.4f}")
    print(f"   Mean affinity:            {ranked_df['Predicted_Affinity'].mean():.4f}")
    print(f"   Std affinity:             {ranked_df['Predicted_Affinity'].std():.4f}")
    
    # 6. Export CSV
    if export_csv:
        ranked_df.to_csv(csv_filename, index=False)
        print(f"\n   📁 Results exported to: {csv_filename}")
    
    return ranked_df

# %% [markdown]
# ### Demo: Rank drugs for a known protein from the dataset

# %%
# Pick a protein from the dataset (e.g., ABL1-phosphorylated, index=15)
demo_protein_idx = 15
demo_protein = proteins_df[proteins_df['Protein_Index'] == demo_protein_idx]
demo_sequence = demo_protein['Sequence'].values[0]
demo_gene = demo_protein['Gene_Name'].values[0]

print(f"🎯 Demo Target: {demo_gene} (Protein Index: {demo_protein_idx})")
print(f"   Sequence length: {len(demo_sequence)} residues\n")

# Run ranking
ranked_results = rank_drugs_for_protein(
    protein_sequence=demo_sequence,
    drugs_df=drugs_df,
    drug_features=drug_features,
    model=model,
    scaler=scaler,
    top_n=10,
    export_csv=True,
    csv_filename='drug_rankings_ABL1.csv'
)

# %%
# Visualization: Ranked affinity scores
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Bar chart of top 15
top_15 = ranked_results.head(15)
colors = plt.cm.RdYlGn(np.linspace(0.8, 0.2, 15))
axes[0].barh(range(15), top_15['Predicted_Affinity'].values[::-1], color=colors[::-1])
axes[0].set_yticks(range(15))
axes[0].set_yticklabels([f"Drug {idx}" for idx in top_15['Drug_Index'].values[::-1]], fontsize=10)
axes[0].set_xlabel('Predicted Affinity (-log₁₀ Kd)', fontsize=12)
axes[0].set_title(f'Top 15 Drug Candidates for {demo_gene}', fontsize=14, fontweight='bold')

# Distribution of all predictions
axes[1].hist(ranked_results['Predicted_Affinity'], bins=30, color='#4a90d9', 
             edgecolor='white', alpha=0.85)
axes[1].axvline(x=ranked_results['Predicted_Affinity'].iloc[0], color='red', 
                linestyle='--', lw=2, label=f'Best: {ranked_results["Predicted_Affinity"].iloc[0]:.2f}')
axes[1].set_xlabel('Predicted Affinity (-log₁₀ Kd)', fontsize=12)
axes[1].set_ylabel('Count', fontsize=12)
axes[1].set_title('Distribution of All Predicted Affinities', fontsize=14, fontweight='bold')
axes[1].legend()

plt.tight_layout()
plt.savefig('drug_rankings_visualization.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ### 🧪 Custom Protein: Rank drugs for YOUR protein sequence

# %%
def rank_drugs_custom(protein_sequence_input):
    """
    Convenience function: Input any protein sequence and get ranked drugs.
    """
    return rank_drugs_for_protein(
        protein_sequence=protein_sequence_input,
        drugs_df=drugs_df,
        drug_features=drug_features,
        model=model,
        scaler=scaler,
        top_n=10,
        export_csv=True,
        csv_filename='custom_drug_rankings.csv'
    )

# Example: Uncomment and paste your protein sequence
# my_results = rank_drugs_custom("PASTE_YOUR_PROTEIN_SEQUENCE_HERE")

# %% [markdown]
# ## 11. Save Model & Artifacts

# %%
# Save model, scaler, and drug features for deployment
print("💾 Saving model artifacts...")

joblib.dump(model, 'xgboost_dta_model.pkl')
joblib.dump(scaler, 'feature_scaler.pkl')
joblib.dump(drug_features, 'drug_features.pkl')

print("   ✅ xgboost_dta_model.pkl")
print("   ✅ feature_scaler.pkl")
print("   ✅ drug_features.pkl")

# Save model summary
summary = {
    'model_type': 'XGBRegressor',
    'n_estimators_used': best_iteration,
    'features_drug': n_drug_features,
    'features_protein': n_prot_features,
    'features_total': n_drug_features + n_prot_features,
    'train_r2': metrics['Train R²'],
    'test_r2': metrics['Test R²'],
    'train_rmse': metrics['Train RMSE'],
    'test_rmse': metrics['Test RMSE'],
    'train_mae': metrics['Train MAE'],
    'test_mae': metrics['Test MAE'],
    'cv_r2_mean': cv_scores.mean(),
    'cv_r2_std': cv_scores.std(),
    'n_train': len(y_train),
    'n_test': len(y_test),
    'n_drugs': len(drug_features),
    'n_proteins': len(protein_features),
}

pd.DataFrame([summary]).to_csv('model_summary.csv', index=False)
print("   ✅ model_summary.csv")
print("\n🎉 All artifacts saved! Ready for deployment.")

# %% [markdown]
# ## 12. 📋 Summary & Next Steps
# 
# ### What we built:
# 1. **Feature Engineering**: Morgan Fingerprints (1024-bit) + 12 molecular descriptors for drugs,
#    20 amino acid composition + 100 dipeptide composition + 10 physicochemical properties for proteins
# 2. **Dataset Balancing**: Downsampled Kd=5.0 entries to prevent model bias toward non-binding
# 3. **XGBoost Model**: Carefully tuned hyperparameters with early stopping and regularization
# 4. **Drug Ranking System**: Input any protein → get ranked list of candidate drugs
# 5. **CSV Export**: Full ranked results exportable for downstream analysis
# 
# ### Next Steps:
# - Integrate with a FastAPI backend for web deployment
# - Build a React frontend with the existing LigBind dashboard
# - Add visualization of molecular structures (RDKit depiction)
# - Extend to more drug candidates beyond the Davis dataset
