import os
import joblib
import logging
import traceback
from functools import lru_cache
from math import exp
from flask import Flask, request, jsonify, render_template, abort

MODEL_PATH = os.environ.get('MODEL_PATH') or os.path.join(os.path.dirname(__file__), 'models', 'final_pipeline.joblib')
API_KEY = os.environ.get('API_KEY')
app = Flask(__name__, static_folder='static', template_folder='templates')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@lru_cache(maxsize=1)
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
    info = {'model': model, 'is_pipeline': False, 'tfidf': None, 'clf': None}
    try:
        if hasattr(model, 'named_steps'):
            info['is_pipeline'] = True
            steps = model.named_steps
            if 'tfidf' in steps:
                info['tfidf'] = steps['tfidf']
            elif 'vectorizer' in steps:
                info['tfidf'] = steps['vectorizer']
            info['clf'] = list(steps.values())[-1]
        else:
            info['clf'] = model
    except Exception:
        logger.exception('Error introspecting loaded model pipeline.')
    return info

@app.before_request
def check_api_key():
    if API_KEY:
        if request.method != 'GET':
            key = request.headers.get('X-API-Key') or request.args.get('api_key')
            if key != API_KEY:
                abort(401, description='Missing or invalid API key')

@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(force=True)
    except Exception:
        return jsonify({'error': 'Invalid JSON body'}), 400
    if not data or 'text' not in data:
        return jsonify({'error': 'Missing `text` in JSON body.'}), 400
    texts = data['text']
    if isinstance(texts, str):
        texts = [texts]
    if not isinstance(texts, (list, tuple)) or not all(isinstance(t, str) for t in texts):
        return jsonify({'error': '`text` must be a string or list of strings.'}), 400
    try:
        info = load_model()
    except Exception as e:
        logger.error('Model load error: %s', str(e))
        return jsonify({'error': f"Model not available: {str(e)}"}), 500
    model = info['model']
    try:
        if info.get('is_pipeline'):
            preds = model.predict(texts)
            proba_list = []
            explanations = [{} for _ in texts]
            if hasattr(model, 'predict_proba'):
                proba_arr = model.predict_proba(texts)
                proba_list = [float(p[1]) for p in proba_arr]
            else:
                if info.get('tfidf') is not None and info.get('clf') is not None:
                    tfidf = info['tfidf']
                    clf = info['clf']
                    X = tfidf.transform(texts)
                    if hasattr(clf, 'predict_proba'):
                        proba_list = clf.predict_proba(X)[:,1].tolist()
                    elif hasattr(clf, 'decision_function'):
                        from scipy.special import expit
                        proba_list = expit(clf.decision_function(X)).tolist()
                    else:
                        proba_list = [float(p) for p in preds]
                else:
                    proba_list = [float(p) for p in preds]
        else:
            preds = model.predict(texts)
            if hasattr(model, 'predict_proba'):
                proba_list = model.predict_proba(texts)[:,1].tolist()
            elif hasattr(model, 'decision_function'):
                from scipy.special import expit
                proba_list = expit(model.decision_function(texts)).tolist()
            else:
                proba_list = [float(p) for p in preds]
        results = []
        for p, pr in zip(preds, proba_list):
            results.append({'prediction': int(p), 'probability': float(pr)})
        return jsonify({'results': results}), 200
    except Exception as e:
        logger.exception('Error during inference')
        return jsonify({'error': f'Inference error: {str(e)}', 'trace': traceback.format_exc()}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)), debug=bool(os.environ.get('FLASK_DEBUG', False)))