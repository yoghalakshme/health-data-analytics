import json
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template
from scipy import stats
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)
np.random.seed(42)
N = 500

def generate_dataset():
    age        = np.random.randint(20, 80, N)
    bmi        = np.round(np.random.normal(27, 5, N).clip(15, 50), 1)
    bp_sys     = np.random.normal(120, 18, N).clip(80, 200).astype(int)
    bp_dia     = np.random.normal(80, 12, N).clip(50, 130).astype(int)
    glucose    = np.random.normal(100, 25, N).clip(60, 300).astype(int)
    cholesterol= np.random.normal(200, 40, N).clip(100, 350).astype(int)
    smoking    = np.random.choice([0, 1], N, p=[0.65, 0.35])
    exercise   = np.random.choice([0, 1, 2], N, p=[0.3, 0.4, 0.3])   # 0=none,1=moderate,2=active
    family_hx  = np.random.choice([0, 1], N, p=[0.6, 0.4])
    gender     = np.random.choice(['Male', 'Female'], N)

    def sigmoid(x): return 1 / (1 + np.exp(-x))

    p_diabetes = sigmoid(
        -5 + 0.05*age + 0.08*bmi + 0.02*(glucose-100) + 0.01*(cholesterol-200)
        + 0.4*smoking - 0.3*exercise + 0.5*family_hx
    )
    p_hypertension = sigmoid(
        -4 + 0.04*age + 0.06*bmi + 0.03*(bp_sys-120) + 0.5*smoking
        - 0.2*exercise + 0.4*family_hx
    )
    p_heart = sigmoid(
        -6 + 0.05*age + 0.04*bmi + 0.02*(cholesterol-200) + 0.03*(bp_sys-120)
        + 0.6*smoking - 0.4*exercise + 0.7*family_hx
    )
    p_obesity = sigmoid(-3 + 0.12*bmi - 0.5*exercise)

    diabetes     = (np.random.rand(N) < p_diabetes).astype(int)
    hypertension = (np.random.rand(N) < p_hypertension).astype(int)
    heart_disease= (np.random.rand(N) < p_heart).astype(int)
    obesity      = (bmi >= 30).astype(int)

    df = pd.DataFrame({
        'Age': age, 'BMI': bmi, 'Systolic_BP': bp_sys, 'Diastolic_BP': bp_dia,
        'Glucose': glucose, 'Cholesterol': cholesterol,
        'Smoking': smoking, 'Exercise_Level': exercise,
        'Family_History': family_hx, 'Gender': gender,
        'Diabetes': diabetes, 'Hypertension': hypertension,
        'Heart_Disease': heart_disease, 'Obesity': obesity
    })
    return df

DF = generate_dataset()
NUMERIC_COLS = ['Age', 'BMI', 'Systolic_BP', 'Diastolic_BP', 'Glucose', 'Cholesterol']
DISEASE_COLS = ['Diabetes', 'Hypertension', 'Heart_Disease', 'Obesity']

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/overview')
def overview():
    total = len(DF)
    disease_counts = {d: int(DF[d].sum()) for d in DISEASE_COLS}
    avg_age  = round(float(DF['Age'].mean()), 1)
    avg_bmi  = round(float(DF['BMI'].mean()), 1)
    avg_glu  = round(float(DF['Glucose'].mean()), 1)
    avg_chol = round(float(DF['Cholesterol'].mean()), 1)
    return jsonify({
        'total_patients': total,
        'disease_counts': disease_counts,
        'averages': {'age': avg_age, 'bmi': avg_bmi,
                     'glucose': avg_glu, 'cholesterol': avg_chol}
    })

@app.route('/api/descriptive')
def descriptive():
    desc = DF[NUMERIC_COLS].describe().round(2)
    result = {}
    for col in NUMERIC_COLS:
        result[col] = {
            'mean':  round(float(desc.loc['mean', col]), 2),
            'std':   round(float(desc.loc['std',  col]), 2),
            'min':   round(float(desc.loc['min',  col]), 2),
            'max':   round(float(desc.loc['max',  col]), 2),
            'q25':   round(float(desc.loc['25%',  col]), 2),
            'q50':   round(float(desc.loc['50%',  col]), 2),
            'q75':   round(float(desc.loc['75%',  col]), 2),
        }
    return jsonify(result)

@app.route('/api/correlation')
def correlation():
    cols = NUMERIC_COLS + DISEASE_COLS
    corr = DF[cols].corr().round(3)
    return jsonify({
        'labels': cols,
        'matrix': corr.values.tolist()
    })

@app.route('/api/disease_by_age')
def disease_by_age():
    bins   = [20, 30, 40, 50, 60, 70, 80]
    labels = ['20-30', '30-40', '40-50', '50-60', '60-70', '70-80']
    tmp = DF.copy()
    tmp['Age_Group'] = pd.cut(tmp['Age'], bins=bins, labels=labels, right=False)
    result = {}
    for d in DISEASE_COLS:
        grp = tmp.groupby('Age_Group', observed=True)[d].mean().round(3)
        result[d] = grp.tolist()
    return jsonify({'labels': labels, 'data': result})

@app.route('/api/risk_factors')
def risk_factors():
    results = {}
    for disease in DISEASE_COLS:
        pos = DF[DF[disease] == 1]
        neg = DF[DF[disease] == 0]
        factors = {}
        for col in NUMERIC_COLS:
            t, p = stats.ttest_ind(pos[col], neg[col])
            factors[col] = {
                'positive_mean': round(float(pos[col].mean()), 2),
                'negative_mean': round(float(neg[col].mean()), 2),
                'p_value': round(float(p), 4),
                'significant': bool(p < 0.05)
            }
        results[disease] = factors
    return jsonify(results)

@app.route('/api/distribution/<column>')
def distribution(column):
    if column not in NUMERIC_COLS:
        return jsonify({'error': 'Invalid column'}), 400
    vals = DF[column].tolist()
    hist, edges = np.histogram(vals, bins=20)
    return jsonify({
        'counts': hist.tolist(),
        'edges':  [round(e, 1) for e in edges.tolist()]
    })

@app.route('/api/gender_disease')
def gender_disease():
    result = {}
    for d in DISEASE_COLS:
        grp = DF.groupby('Gender')[d].mean().round(3)
        result[d] = {'Male': float(grp.get('Male', 0)),
                     'Female': float(grp.get('Female', 0))}
    return jsonify(result)

@app.route('/api/scatter/<x_col>/<y_col>')
def scatter(x_col, y_col):
    if x_col not in NUMERIC_COLS or y_col not in NUMERIC_COLS:
        return jsonify({'error': 'Invalid columns'}), 400
    sample = DF[[x_col, y_col, 'Diabetes', 'Heart_Disease']].sample(200, random_state=1)
    return jsonify({
        'x': sample[x_col].tolist(),
        'y': sample[y_col].tolist(),
        'diabetes': sample['Diabetes'].tolist(),
        'heart': sample['Heart_Disease'].tolist()
    })

@app.route('/api/patients')
def patients():
    sample = DF.head(20).copy()
    sample['Risk_Score'] = (
        sample['Diabetes'] + sample['Hypertension'] +
        sample['Heart_Disease'] + sample['Obesity']
    )
    records = sample.to_dict(orient='records')
    return jsonify(records)

if __name__ == '__main__':
    app.run(debug=True, port=5050)
