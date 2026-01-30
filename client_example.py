
import requests, time
API_URL = 'http://127.0.0.1:5000/predict'
texts = ['I loved the movie, it was great!', 'Terrible product, broke on day 1.']
r = requests.post(API_URL, json={'text': texts}, timeout=10)
print(r.status_code, r.json())
