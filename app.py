from flask import Flask, request, jsonify
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

xgb_model = joblib.load('fraud_xgb_model.pkl')
iso_model  = joblib.load('fraud_iso_model.pkl')
scaler     = joblib.load('fraud_scaler.pkl')

THRESHOLD = 0.35

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    df   = pd.DataFrame([data])

    # Step 1 — Scale Time only (that's what scaler was trained on)
    df['Time_scaled'] = scaler.transform(df[['Time']])
    
    # Step 2 — Rename Amount to Amount_scaled (it wasn't scaled, just renamed)
    df['Amount_scaled'] = df['Amount']
    
    # Step 3 — Drop original columns
    df.drop(['Time', 'Amount'], axis=1, inplace=True)

    # Step 4 — Reorder columns to match Isolation Forest training order
    iso_cols = ['V1','V2','V3','V4','V5','V6','V7','V8','V9','V10',
                'V11','V12','V13','V14','V15','V16','V17','V18','V19','V20',
                'V21','V22','V23','V24','V25','V26','V27','V28',
                'Amount_scaled','Time_scaled']
    df = df.reindex(columns=iso_cols, fill_value=0)

    # Step 5 — Get Isolation Forest score and predict
    iso_score = iso_model.decision_function(df)
    X_input   = np.column_stack([df.values, iso_score])
    prob      = xgb_model.predict_proba(X_input)[0][1]
    risk      = 'HIGH' if prob > 0.7 else 'MEDIUM' if prob > THRESHOLD else 'LOW'
    return jsonify({
        'fraud_probability': round(float(prob), 4),
        'risk_level':        risk,
        'action':            'BLOCK' if risk == 'HIGH' else 'REVIEW' if risk == 'MEDIUM' else 'ALLOW'
    })

@app.route('/health')
def health():
    return jsonify({'status': 'ok'})

if __name__ == '__main__':
    app.run(debug=True, port=5001)