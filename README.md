# AIC 2026 Retrieval Pipeline MVP

System pipeline for AIC 2026 challenge: Query Understanding -> Multi-engine Retrieval -> Fusion -> Reranking.

## Environment Configuration

Copy `.env.example` to `.env` and fill in external service configuration:

```dotenv
# SigLIP Remote Embedding API
SIGLIP_EMBED_BASE_URL=https://ai.huudung.codes
SIGLIP_EMBED_API_TOKEN=aic_secret_token_2026
SIGLIP_EMBED_MODEL=siglip
SIGLIP_VECTOR_SIZE=1152

# Qdrant Vector Database
QDRANT_URL=https://qdrant.huudung.codes
QDRANT_API_KEY=AIC2026#
QDRANT_COLLECTION=siglip2_vector

# Azure AI Foundry Query Enhancement
AZURE_FOUNDRY_ENDPOINT=https://testappazure.services.ai.azure.com/openai/v1
AZURE_FOUNDRY_API_KEY=your_azure_api_key
AZURE_FOUNDRY_DEPLOYMENT=gpt-5-nano
```

## Setup & Installation

```bash
pip install -r pyproject.toml
```

## Running the API

```bash
python -m uvicorn app.main:app --reload --port 8000
```

Health check:
```bash
curl http://localhost:8000/health
```

Smoke test:
```bash
curl -X POST http://localhost:8000/api/v1/search -H "Content-Type: application/json" -d '{"query": "red car"}'
```

## Tests

```bash
# Run offline unit & integration tests
pytest

# Run live retrieval integration smoke test
pytest -m live_retrieval
```
