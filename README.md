# AIC 2026 Retrieval Pipeline MVP

System pipeline for AIC 2026 challenge: Query Understanding -> Multi-engine Retrieval -> Fusion -> Reranking.

## Requirements
* Python >= 3.10
* Docker & Docker Compose (optional)

## Setup

```bash
cd backend
pip install -e .
```

## Running the API

```bash
uvicorn app.main:app --reload
```

Health check:
```bash
curl http://localhost:8000/health
```

## Tests

```bash
pytest
```
