"""
Step 4b: Store the chunk vectors and find the most similar ones to a question.
We use cosine similarity, written with numpy (no vector-database library).
"""
import json
import os
import numpy as np

from rag.embeddings import embed_documents, embed_query

INDEX_PATH = os.path.join("data", "index.json")


class VectorStore:
    def __init__(self):
        self.chunks = []      # list of dicts: id, text, source, section
        self.vectors = None   # numpy matrix: one row per chunk

    # ---------- Storage ----------
    def add_chunks(self, chunks):
        """Embed the chunks and keep them with their text and metadata."""
        new_vectors = np.array(embed_documents([c["text"] for c in chunks]))
        self.chunks.extend(chunks)
        if self.vectors is None:
            self.vectors = new_vectors
        else:
            self.vectors = np.vstack([self.vectors, new_vectors])

    def save(self, path=INDEX_PATH):
        data = {"chunks": self.chunks, "vectors": self.vectors.tolist()}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    def load(self, path=INDEX_PATH):
        """Returns True if a saved index was found."""
        if not os.path.exists(path):
            return False
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        self.chunks = data["chunks"]
        self.vectors = np.array(data["vectors"])
        return True

    def clear(self):
        self.chunks, self.vectors = [], None

    def is_empty(self):
        return len(self.chunks) == 0

    # ---------- Retrieval ----------
    def search(self, query, top_k=3):
        """Embed the question, compare it with every chunk, return the best top_k."""
        if self.is_empty():
            return []
        q = np.array(embed_query(query))

        # cosine similarity = (a · b) / (|a| * |b|)
        scores = self.vectors @ q / (np.linalg.norm(self.vectors, axis=1) * np.linalg.norm(q))

        best = np.argsort(scores)[::-1][:top_k]     # indexes of the highest scores
        results = []
        for i in best:
            chunk = dict(self.chunks[i])
            chunk["score"] = round(float(scores[i]), 3)
            results.append(chunk)
        return results


# Quick test: python -m rag.retrieval
if __name__ == "__main__":
    import glob
    from rag.document_loader import load_docx
    from rag.chunking import chunk_blocks

    path = glob.glob("data/*.docx")[0]
    store = VectorStore()
    store.add_chunks(chunk_blocks(load_docx(path), os.path.basename(path)))
    store.save()
    print("Saved", len(store.chunks), "chunks to", INDEX_PATH)

    for question in ["What is the minimum attendance requirement?",
                     "What are the prerequisites for Machine Learning?",
                     "How many credits is Database Systems?",
                     "What is the scholarship policy?"]:
        print("\nQ:", question)
        for r in store.search(question):
            print(f"   {r['score']}  [{r['section']}]  {r['text'][:70]!r}")