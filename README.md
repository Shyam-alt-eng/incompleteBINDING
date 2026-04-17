# 🧬 LigBind: AI Drug-Target Discovery System

LigBind is a professional-grade drug-target affinity (DTA) prediction and discovery system built for high-performance chemical screening. It utilizes an ensemble of Gradient Boosting (**XGBoost**) and Artificial Neural Networks (**ANN**) to rank drug candidates against specific protein targets from the Davis dataset.

---

## 🚀 Features

- **Drug Competition Leaderboard**: Ranks 68 clinical-grade drugs based on their predicted binding strength ($pKd$).
- **Searchable Protein Library**: Instantly search through **433 unique protein targets** by Gene Name (e.g., ABL1, EGFR, COVID-19 Mpro).
- **Ensemble ML Engine**: Combines the precision of XGBoost with the deep representation learning of Keras/TensorFlow.
- **Modern UI**: A premium, "Bio-Tech" dashboard built with React and Vanilla CSS, featuring glassmorphism and real-time affinity meters.
- **Copy Feature**: Quickly copy SMILES strings of top candidates for further chemical analysis.

---

## 🏗️ Technical Architecture

### **Backend (FastAPI)**
- **Model Storage**: Pre-trained XGBoost and ANN models.
- **Feature Engineering**: 
    - **Chemicals**: 512-bit Morgan Fingerprints (RDKit).
    - **Proteins**: Amino acid frequency vectors and electrostatic charge analysis.
- **REST API**: Serves ranking predictions and the protein library via high-speed endpoints.

### **Frontend (React)**
- **UI Framework**: Vite + React.
- **Styling**: Hand-crafted Vanilla CSS (Glassmorphism design).
- **Icons**: Lucide-React.

---

## 🛠️ Setup & Installation

### 1. Prerequisites
- Python 3.10+
- Node.js & npm
- RDKit (`pip install rdkit`)

### 2. Backend Setup
```bash
cd backend
# Install dependencies
pip install fastapi uvicorn pandas numpy xgboost tensorflow scikit-learn joblib rdkit
# Launch API
python main.py
```

### 3. Frontend Setup
```bash
cd frontend
# Install dependencies
npm install
# Launch Dashboard
npm run dev
```

---

## 📊 Dataset & ML Performance

- **Target Dataset**: Davis Kinase Dataset.
- **Transformation**: Raw Kd values transformed to $pKd$ ($-\log_{10}(Kd)$).
- **Model Performance**: Achieved an $R^2 \approx 0.55$ during training benchmarks.

---

## 📝 License

This project was built as part of an AI Researcher Hackathon. Feel free to use and modify for architectural and research purposes.

---

**Built by [Your Name/GitHub Handle]**  
*Powering the future of computational drug discovery.*
