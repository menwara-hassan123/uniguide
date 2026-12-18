"""
Step 4a: Turn text into vectors (lists of numbers) with Gemini.
"""
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
DIMENSIONS = 768      # smaller than the default 3072: faster and still accurate
BATCH_SIZE = 50       # how many texts we send in one request


def embed_texts(texts, task_type):
    """texts: list of strings.
    task_type: 'RETRIEVAL_DOCUMENT' for chunks, 'RETRIEVAL_QUERY' for the question.
    Returns one vector (list of floats) for each text."""
    vectors = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]
        result = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=DIMENSIONS,
            ),
        )
        vectors.extend(e.values for e in result.embeddings)
    return vectors


def embed_documents(texts):
    return embed_texts(texts, "RETRIEVAL_DOCUMENT")


def embed_query(text):
    return embed_texts([text], "RETRIEVAL_QUERY")[0]


# Quick test: python -m rag.embeddings
if __name__ == "__main__":
    vecs = embed_documents(["Students must attend 75% of lectures.", "GPA is on a 4.0 scale."])
    print("Number of vectors:", len(vecs), "| length of each:", len(vecs[0]))