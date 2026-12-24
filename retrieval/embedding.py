"""Search by MEANING: turn every text into a list of numbers (a vector) and find the closest ones.

A search system is just a function: search(query, top_k) -> list of dialogue ids, best first.
"""
import numpy as np


def load_model(name: str, device: str = "cpu"):
    """Load an embedding model from Hugging Face (downloaded once, then cached on your machine).

    device="cpu" on purpose. Left alone, PyTorch picks the Mac's GPU ("mps"), and on some macOS
    versions that crashes with "Metal ... language version ... incompatible with this OS".
    For a few thousand short texts the CPU is fast enough.
    """
    from sentence_transformers import SentenceTransformer   # imported here: it is a heavy library, only needed when used

    return SentenceTransformer(name, device=device)


class EmbeddingSearch:
    """Rank dialogues by how close their meaning is to the question.

    `model` is anything with an .encode(list_of_texts) method that returns one vector per text.
    Passing the model in (instead of loading it here) lets tests use a tiny fake one.
    """

    def __init__(self, ids: list[str], texts: list[str], model, doc_prefix: str = "", query_prefix: str = ""):
        self.ids = ids
        self.model = model
        self.query_prefix = query_prefix       # some models want "query: " / "passage: " in front of the text
        self.vectors = self.embed([doc_prefix + text for text in texts])    # one row per dialogue, computed once

# Claude - The doc_prefix and query_prefix options are for M2.3. Some models (the e5 family) expect text like query: ... 
# and passage: ..., and forgetting that quietly hurts scores.

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.asarray(self.model.encode(texts), dtype=float)
        lengths = np.linalg.norm(vectors, axis=1, keepdims=True)    # the length of each vector
        lengths[lengths == 0] = 1                                   # an all-zero vector would divide by zero
        return vectors / lengths                                    # now every vector has length 1

    def __call__(self, query: str, top_k: int) -> list[str]:
        query_vector = self.embed([self.query_prefix + query])[0]
        # With length-1 vectors, the dot product IS the cosine similarity: 1.0 = same direction
        # (same meaning), 0 = unrelated. One multiplication scores every dialogue at once.
        scores = self.vectors @ query_vector # Claude: Matrix multiplication - here "every dialogue vector times the question vector".
        best = np.argsort(-scores, kind="stable")[:top_k]           # positions of the highest scores, best first
        return [self.ids[position] for position in best]