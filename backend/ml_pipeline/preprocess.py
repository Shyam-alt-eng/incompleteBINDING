import pandas as pd
import numpy as np
import os

def load_and_preprocess():
    print("Loading datasets...")
    drugs = pd.read_csv('datasets/drugs.csv')
    proteins = pd.read_csv('datasets/proteins.csv')
    affinity = pd.read_csv('datasets/drug_protein_affinity.csv')

    print("Merging datasets...")
    # Merge drugs and affinity
    df = pd.merge(affinity, drugs, on='Drug_Index')
    # Merge with proteins
    df = pd.merge(df, proteins, on='Protein_Index')

    print(f"Dataset shape after merging: {df.shape}")

    # Log transform affinity: y_log = log1p(y)
    # The Davis dataset usually records Kd values. pKd = -log10(Kd/1e9) is common,
    # but the user requested log1p(y). I will follow the user's specific request.
    print("Applying log transformation to Affinity...")
    df['Affinity_Log'] = np.log1p(df['Affinity'])

    # Drop any missing values
    df = df.dropna(subset=['SMILES', 'Sequence', 'Affinity_Log'])
    
    # Save the processed data
    if not os.path.exists('data'):
        os.makedirs('data')
        
    df.to_csv('data/processed_data.csv', index=False)
    print("Preprocessed data saved to data/processed_data.csv")
    return df

if __name__ == "__main__":
    load_and_preprocess()
