"""OncoLab — an educational WDBC classifier. Run with python app.py."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

from flask import Flask, jsonify, request
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)
app.json.sort_keys = False
app.config['MAX_CONTENT_LENGTH'] = 8192
fields = ['radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean']
data = load_breast_cancer()
assert list(data.feature_names[:5]) == ['mean ' + f.split('_')[0] for f in fields]
X = data.data[:, :5]
# scikit-learn labels malignant as 0. Use 1 for malignant throughout this app.
y = (data.target_names[data.target] == 'malignant').astype(int)
train, test, labels, truth = train_test_split(X, y, test_size=.2, stratify=data.target, random_state=42)
limits = list(zip(X.min(0).tolist(), X.max(0).tolist()))
models = {}
metrics = {}
# Small, deterministic fit at startup. No uploaded models or saved patient records.
for name, estimator in {
    'Logistic regression': LogisticRegression(),
    'Random forest': RandomForestClassifier(random_state=42),
    'Neural network': MLPClassifier(hidden_layer_sizes=(16,), solver='lbfgs',
                                    alpha=2, max_iter=2000, random_state=42)
}.items():
    model = make_pipeline(StandardScaler(), estimator).fit(train, labels)
    models[name] = model
    pred = model.predict_proba(test)[:, 1] > .5
    metrics[name] = [round(100 * fn(truth, pred), 1) for fn in
                     (accuracy_score, precision_score, recall_score, f1_score)]


@app.get('/')
def index():
    return app.send_static_file('index.html')


@app.get('/data')
def metadata():
    return jsonify(fields=fields, limits=limits, metrics=metrics,
                   examples=test[[3, 10, 11, 5, 2, 1]].tolist(),
                   points=train[:, :2].tolist(), labels=labels.tolist())


@app.post('/predict')
def predict():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify(error='Send a JSON object with five measurements.'), 400
    selected = body.get('model', 'Logistic regression')
    if not isinstance(selected, str) or selected not in models:
        return jsonify(error='Choose a listed model.'), 400
    row = []
    for field, (lo, hi) in zip(fields, limits):
        value = body.get(field)
        try:
            if isinstance(value, bool):
                raise ValueError
            value = float(value)
            if not lo <= value <= hi:
                raise ValueError
        except (ValueError, TypeError, OverflowError):
            return jsonify(error=f'{field} must be between {lo} and {hi} for this demo.'), 400
        row.append(value)
    scores = {n: float(m.predict_proba([row])[0, 1]) for n, m in models.items()}
    # Replace one feature at a time with its training median. This is sensitivity,
    # not causal attribution. Some combinations may not occur in real samples.
    variants = np.tile(row, (len(row), 1))
    np.fill_diagonal(variants, np.median(train, axis=0))
    delta = 100 * (scores[selected] - models[selected].predict_proba(variants)[:, 1])
    return jsonify(prediction='Malignant' if scores[selected] > .5 else 'Benign',
                   ratio=round(scores[selected] * 100, 2), model=selected,
                   scores={k: v * 100 for k, v in scores.items()},
                   sensitivity=delta.tolist(), educational_only=True)


if __name__ == '__main__':
    app.run()
