import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from collections import Counter

# --- CACHE for speed ---
fp_cache = {}

def get_morgan_fingerprint(smiles, radius=2, n_bits=512):
    """Convert SMILES to Morgan Fingerprint (matching user's Colab improvements)."""
    if smiles in fp_cache:
        return fp_cache[smiles]

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            fp = np.array(AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits))
        else:
            fp = np.zeros(n_bits)
    except:
        fp = np.zeros(n_bits)

    fp_cache[smiles] = fp
    return fp

def get_protein_features(sequence):
    """Convert protein sequence to amino acid frequency features (improved logic)."""
    amino_acids = 'ACDEFGHIKLMNPQRSTVWY'
    seq = str(sequence).upper()

    counts = Counter(seq)
    total = len(seq) if len(seq) > 0 else 1
    
    aa_freq = [counts[aa] / total for aa in amino_acids]
    
    # Matching user's improved features
    length_feature = [total]
    charge_feature = [(counts['K'] + counts['R'] - counts['D'] - counts['E']) / total]
    
    return np.array(aa_freq + length_feature + charge_feature)

def extract_all_features(df, smiles_col='Canonical_SMILES', seq_col='Sequence'):
    """Extract features for the entire dataframe."""
    print("Extracting features...")
    smiles_features = np.stack(df[smiles_col].apply(get_morgan_fingerprint).values)
    protein_features = np.stack(df[seq_col].apply(get_protein_features).values)
    
    return np.hstack([smiles_features, protein_features])
