# PDF RAG System

A Retrieval-Augmented Generation (RAG) system for searching and querying PDF documents using Elasticsearch and OpenAI.

## Features

- Create and manage Elasticsearch indices
- Process and index PDF documents with automatic chunking
- Hybrid search combining keyword and vector similarity
- Query rewriting and decomposition for better results
- Reranking of search results
- AI-powered answer generation

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set environment variables:
```bash
export OPENAI_API_KEY=your_openai_api_key
export ES_USERNAME=your_elasticsearch_username
export ES_PASSWORD=your_elasticsearch_password
```

3. Update `src/config.py` with your service URLs if needed:
- `EMBEDDING_URL`: URL for embedding service
- `RERANK_URL`: URL for reranking service
- `ES_URL`: Elasticsearch URL

## Usage

Run the main application:
```bash
python src/main.py
```

### Options

1. **Create index** - Create a new Elasticsearch index
2. **Delete index** - Delete an existing index
3. **Add PDF to existing index** - Process and index a PDF file
4. **Search in existing index** - Search and get AI-generated answers
5. **List indices** - Show all available indices with their sizes
6. **Exit** - Quit the application

## Project Structure

```
src/
├── main.py              # Main CLI interface
├── config.py            # Configuration (URLs, debug mode)
├── es_client.py         # Elasticsearch client and operations
├── openai_client.py     # OpenAI client and API functions
├── http_services.py     # HTTP-based services (embedding, reranking)
├── document.py          # PDF processing and chunking
└── search.py            # Search and retrieval logic
```

## Requirements

- Python 3.9+
- Elasticsearch
- OpenAI API key
- External embedding and reranking services

