from flask import Flask, request, jsonify, render_template
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, GridSearchCV

app = Flask(__name__)

def train_models():
    np.random.seed(42)
    n = 517
    df = pd.DataFrame({
        'month': np.random.choice(['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec'], n),
        'day':   np.random.choice(['mon','tue','wed','thu','fri','sat','sun'], n),
        'FFMC':  np.random.uniform(18.7, 96.2, n),
        'DMC':   np.random.uniform(1.1, 291.3, n),
        'DC':    np.random.uniform(7.9, 860.6, n),
        'ISI':   np.random.uniform(0, 56.1, n),
        'temp':  np.random.uniform(2.2, 33.3, n),
        'RH':    np.random.randint(15, 100, n),
        'wind':  np.random.uniform(0.4, 9.4, n),
        'rain':  np.random.choice([0]*490 + list(np.random.uniform(0.1, 6.4, 27)), n),
        'area':  np.random.exponential(12, n).clip(0, 1090)
    })

    le = LabelEncoder()
    df['month'] = le.fit_transform(df['month'])
    df['day']   = le.fit_transform(df['day'])

    def get_risk(area):
        if area == 0:    return 'Low'
        elif area <= 25: return 'Medium'
        else:            return 'High'

    df['risk'] = df['area'].apply(get_risk)

    features = ['temp', 'RH', 'wind', 'rain', 'FFMC', 'DMC', 'DC', 'ISI', 'month', 'day']
    X       = df[features]
    y_class = df['risk']
    y_reg   = df['area']

    scaler   = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=features)

    X_train, X_test, yc_train, yc_test = train_test_split(X_scaled, y_class, test_size=0.2, random_state=42)
    _,       _,      yr_train, yr_test  = train_test_split(X_scaled, y_reg,   test_size=0.2, random_state=42)

    # Hyperparameter tuning
    param_grid = {
        'n_estimators':      [50, 100],
        'max_depth':         [5, 10, None],
        'min_samples_split': [2, 5]
    }

    grid_clf = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=3, scoring='accuracy')
    grid_clf.fit(X_train, yc_train)

    grid_reg = GridSearchCV(RandomForestRegressor(random_state=42), param_grid, cv=3, scoring='neg_mean_absolute_error')
    grid_reg.fit(X_train, yr_train)

    return grid_clf.best_estimator_, grid_reg.best_estimator_, scaler

print("Training models with tuning...")
clf, reg, scaler = train_models()
print("Models ready!")

FEATURES = ['temp', 'RH', 'wind', 'rain', 'FFMC', 'DMC', 'DC', 'ISI', 'month', 'day']

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    input_df = pd.DataFrame([{
        'temp':  float(data['temp']),
        'RH':    float(data['humidity']),
        'wind':  float(data['wind']),
        'rain':  float(data['rain']),
        'FFMC':  float(data['ffmc']),
        'DMC':   float(data['dmc']),
        'DC':    float(data['dc']),
        'ISI':   float(data['isi']),
        'month': int(data['month']),
        'day':   int(data['day']),
    }])
    scaled = pd.DataFrame(scaler.transform(input_df), columns=FEATURES)
    risk   = clf.predict(scaled)[0]
    area   = round(float(reg.predict(scaled)[0]), 2)
    return jsonify({'risk': risk, 'area': area})

if __name__ == '__main__':
    app.run(debug=True)
