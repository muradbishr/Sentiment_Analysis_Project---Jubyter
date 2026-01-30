# API.md

POST /predict
Body: {"text": "string or [strings]"}
Responses: 200 -> {results: [{prediction, probability}]}, 400 -> {error}, 500 -> {error}
Auth: optional X-API-Key header (set API_KEY env var)