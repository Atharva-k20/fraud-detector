import requests

data = {
    'Amount': 8000,
    'Time': 3,
    'V1': -5.0, 'V2': 4.0, 'V3': -3.0,
    'V4': 0, 'V5': 0, 'V6': 0, 'V7': 0,
    'V8': 0, 'V9': 0, 'V10': 0, 'V11': 0,
    'V12': 0, 'V13': 0, 'V14': 0, 'V15': 0,
    'V16': 0, 'V17': 0, 'V18': 0, 'V19': 0,
    'V20': 0, 'V21': 0, 'V22': 0, 'V23': 0,
    'V24': 0, 'V25': 0, 'V26': 0, 'V27': 0,
    'V28': 0
}

r = requests.post('http://localhost:5001/predict', json=data)
print(r.json())