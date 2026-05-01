# Real-time Fraud Detection System

Detects credit card fraud on 284K transactions (0.17% fraud rate)
using SMOTE + Isolation Forest + XGBoost ensemble.

## Results
- AUC-PR: 0.87
- 3-tier risk system: BLOCK / REVIEW / ALLOW

## Tech Stack
XGBoost · Isolation Forest · SMOTE · Flask · Scikit-learn

## How to Run
pip install -r requirements.txt
python app.py

## API Usage
POST /predict → returns BLOCK / REVIEW / ALLOW decision

## Key Learnings
- SMOTE applied after train/test split only
- PR curve vs ROC curve for imbalanced data
- Ensemble: Isolation Forest + XGBoost