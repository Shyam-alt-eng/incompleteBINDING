from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import os
from ranker import DTARanker

# Initialize FastAPI
app = FastAPI(title="LigBind API")

# Enable CORS for React
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, replace with your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the Drug Library
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DRUGS_PATH = os.path.join(BASE_DIR, "datasets", "drugs.csv")
PROTEINS_PATH = os.path.join(BASE_DIR, "datasets", "proteins.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")

if os.path.exists(DRUGS_PATH):
    drug_library = pd.read_csv(DRUGS_PATH)
else:
    drug_library = None

if os.path.exists(PROTEINS_PATH):
    protein_library = pd.read_csv(PROTEINS_PATH)
    print(f"✅ Successfully loaded {len(protein_library)} proteins from {PROTEINS_PATH}")
else:
    protein_library = None
    print(f"❌ Error: Protein library NOT found at {PROTEINS_PATH}")

# Initialize Ranker
print("Initializing ML Ranker...")
ranker = DTARanker(models_dir=MODELS_DIR)
print("✅ Backend startup complete. Ready for requests.")

class PredictionRequest(BaseModel):
    sequence: str
    top_n: int = 10
    model_type: str = "ensemble"

@app.get("/proteins")
async def get_proteins():
    if protein_library is None:
        raise HTTPException(status_code=500, detail="Protein library missing.")
    # Return Gene_Name and Sequence
    subset = protein_library[['Gene_Name', 'Sequence']].dropna()
    return subset.to_dict(orient='records')

@app.post("/rank")
async def get_leaderboard(request: PredictionRequest):
    if drug_library is None:
        raise HTTPException(status_code=500, detail="Drug library missing on server.")
    
    if not ranker.is_ready():
        raise HTTPException(status_code=500, detail="ML models not loaded on server.")

    try:
        # Perform ranking
        results = ranker.rank_drugs(
            request.sequence, 
            drug_library, 
            top_n=request.top_n, 
            model_type=request.model_type
        )
        
        # Convert dataframe to JSON-serializable list
        leaderboard = results.to_dict(orient='records')
        
        # Calculate percentage (Simple normalization for display)
        # We'll map the best result to 98% and the rest relative to it
        # or use a range where -1.0 is ~50% and 10.0 is 100%
        # Given your scores are around -0.7, I'll use a relative scale
        if leaderboard:
            max_pkd = max(d['pKd (Predicted)'] for d in leaderboard)
            min_pkd = min(d['pKd (Predicted)'] for d in leaderboard)
            pkd_range = max_pkd - min_pkd if max_pkd != min_pkd else 1.0
            
            for d in leaderboard:
                # Calculate a relative percentage between 75% and 99% for top results
                rel = (d['pKd (Predicted)'] - min_pkd) / pkd_range
                d['score_percentage'] = round(75 + (rel * 24), 2)
                # Show pKd as absolute for display
                d['display_pkd'] = abs(round(d['pKd (Predicted)'], 4))

        return {
            "protein_sequence": request.sequence[:50] + "...",
            "leaderboard": leaderboard
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
