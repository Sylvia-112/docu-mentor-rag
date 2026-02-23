# DocuMentor RAG
A Retrieval-Augmented Generation (RAG) system built in Python, using OpenAI embeddings and cosine similarity vector search

## Overview
This project implements an end-to-end RAG pipeline: 

1. Read document text from file
2. Split into overlapping character-based chunks
3. Generate embedding vectors using OpenAI
4. Perform semantic similarity search using cosine similarity
5. Retrieve the top-k most relevant chunks
6. Generate a grounded answer using an OpenAI language model

## Architecture:
This system demonstrates core RAG architecture without relying on external vector databases or frameworks.

Document → Chunking → Embeddings → Cosine Similarity → Top_k Retrieval → LLM Answer

- **Embedding Model:** `text-embedding-3-small`
- **Answer Model:** `gpt-4o-mini`
- Vector similarity computed manually using NumPy
- Overlapping chunking to preserve contextual continuity

## How to run:
1. Clone repository
2. Create and activate a virtual environment
3. Install dependencies: 
```
pip install -r requirements.txt
```
4. Create a .env file in the root directory: 
```
OPENAI_API_KEY=your_api_key_here
```
5. Run:
```
python main.py
```

## Example Use Case
Tested on publicly available educational medical content from Cleveland Clinic:

What is insulin resistance?. Cleveland Clinic. (2024, November 21). https://my.clevelandclinic.org/health/diseases/22206-insulin-resistance
