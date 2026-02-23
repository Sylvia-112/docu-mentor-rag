# Use math library for vectors and linear algebra
import numpy as np

from dotenv import load_dotenv
from openai import OpenAI

# Read variables from .env file into environment variables
load_dotenv()

# Create instance of OpenAI client to communicate with OpenAI REST API
client = OpenAI()

# OpenAI to use this embedding model to convert text to numerical vectors (embeddings)
EMBED_MODEL = "text-embedding-3-small"


def read_text(path: str) -> str:
    """
    Reads a UTF-8 text file and returns its contents as a string
    """
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """
    Splits text into overlapping character-based chunks.

    Each chunk has up to `chunk_size` characters.
    Consecutive chunks share `overlap` characters to preserve contextual continuity across boundaries

    Parameters:
        text: Full document string to be chunked
        chunk_size: Maximum number of characters per chunk
        overlap: Number of characters shared between adjacent chunks

    Returns:
        List of text chunks (strings).
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    step = chunk_size - overlap

    # Creates overlapping chunks
    # Ex: Chunk 0: text[0:500], chunk 1: text[400:900], chunk 2: text[800:1300], chunk 3: text[1200:1700], ...
    for i in range(0, len(text), step):
        chunk = text[i:i + chunk_size].strip()
        if chunk:
            chunks.append(chunk)

    return chunks


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Converts each input string into an embedding vector (list of floats) using OpenAI

    Parameters:
        texts: list of strings (e.g. document chunks or a single query wrapped in a list)

    Returns:
         List of embedding vectors, one vector per input string / chunk
    """
    # Accesses embeddings endpoint of client API and sends HTTP request
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=texts
    )

    # response.data is a list: one item per input string
    # Each item.embedding is the vector for that string
    return [item.embedding for item in response.data]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """
    Computes cosine similarity between two embedding vectors
    Essentially asking: how similar is the question (query) to the chunk?

    Parameters:
        a: query embedding vector
        b: chunk embedding vector

    Cosine similarity = (a · b) / (||a|| * ||b||)
    Range is [-1, 1]: -1 (opposite), 0 (unrelated), and 1 (very similar)
    """
    # Convert to arrays (lists to mathematical vectors)
    a_vec = np.array(a, dtype=float)
    b_vec = np.array(b, dtype=float)

    # Safeguard against division by zero
    denom = np.linalg.norm(a_vec) * np.linalg.norm(b_vec)
    if denom == 0:
        return 0.0

    # Apply cosine similarity formula
    return float(np.dot(a_vec, b_vec) / denom)


def retrieve(query: str, chunks: list[str], chunk_embeddings: list[list[float]], top_k: int = 3) -> list[tuple[float, str]]:
    """
    Retrieve the top_k most relevant chunks for a given query

    Steps:
    1) Embed the query
    2) Compute cosine similarity to each chunk embedding
    3) Sort by similarity (descending order)
    4) Return top_k (score, chunk) pairs
    """
    # Embed the question, which is the user input
    query_embedding = embed_texts([query])[0]

    # Compare question embedding to every chunk embedding
    # Track similarity scores by storing as tuples: (score, chunk_text)
    scores = []
    for i, chunk_embedding in enumerate(chunk_embeddings):
        score = cosine_similarity(query_embedding, chunk_embedding)
        scores.append((score, chunks[i]))

    # Sort scores by reverse order (descending); greatest similarity scores show up first in list
    scores.sort(reverse=True)

    # Return only the highest scores and corresponding chunks (i.e. up to top_k value)
    return scores[:top_k]


ANSWER_MODEL = "gpt-4o-mini"


def answer_with_llm(query: str, retrieved: list[tuple[float, str]]) -> str:
    """
    Generates a final answer using the retrieved chunks as grounded context.
    Model should only use the provided context
    """
    # retrieved = output from retrieve() i.e. [(score, chunk_text), (score, chunk_text), ...]
    # Where index 0: score and index 1: chunk string
    # Add new lines between strings for readability and ignore scores
    context = "\n\n---\n\n".join(chunk for _, chunk in retrieved)

    # Structure according to OpenAI's Chat Completions API
    messages = [
        {
            "role": "system",
            "content": (
                "You are a research assistant. Answer using ONLY the provided context. "
                "If the context does not contain the answer, respond with: "
                "\"I do not have enough information in the provided document.\""
            ),
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion:\n{query}\n\nAnswer:",
        },
    ]

    # Use chat endpoint from OpenAI REST API
    # Control randomness to lean factual
    resp = client.chat.completions.create(
        model=ANSWER_MODEL,
        messages=messages,
        temperature=0.2,
    )

    # Return the actual text string of the first response from list of responses
    return resp.choices[0].message.content.strip()


def main() -> None:
    """
    Basic retrieval
    - Load document text from data/insulin_resistance.txt
    - Chunk and embed it
    - Ask user for a question
    - Print top matching chunks
    """
    text = read_text("data/insulin_resistance.txt")

    chunks = chunk_text(text, chunk_size=700, overlap=150)
    print(f"Created {len(chunks)} chunks.")

    chunk_embeddings = embed_texts(chunks)
    print("Document embedded.")

    query = input("Ask a question: ").strip()

    results = retrieve(query, chunks, chunk_embeddings, top_k=3)

    print("\nTop Matches:\n")
    for score, chunk in results:
        # Format as float, up to 4 digits past decimal point
        # Add horizontal divider for readability
        print(f"Score: {score:.4f}")
        print(chunk)
        print("-" * 40)

    final_answer = answer_with_llm(query, results)
    print("\nFinal Answer:\n")
    print(final_answer)


if __name__ == "__main__":
    main()
