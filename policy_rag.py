import hashlib
import json
import math
import os
import re
import urllib.error
import urllib.request

POLICIES_DIR = "policies"
CACHE_PATH = "policy_cache.json"
OLLAMA_URL = "http://localhost:11434/api/embeddings"
OLLAMA_MODEL = "nomic-embed-text:latest"
FALLBACK_DIM = 256


def chunk_text(text: str, source: str, chunk_size: int = 250, overlap: int = 40) -> list[dict]:
    """Split policy text into word-bounded chunks with overlap."""
    words = text.split()
    if not words:
        return []

    step = max(1, chunk_size - overlap)
    chunks = []
    idx = 0
    for start in range(0, len(words), step):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunks.append(
            {
                "chunk_id": f"{source}#chunk_{idx}",
                "source": source,
                "text": " ".join(chunk_words),
            }
        )
        idx += 1
        if end >= len(words):
            break
    return chunks


def _fallback_embedding(text: str, dim: int = FALLBACK_DIM) -> list[float]:
    """Deterministic local dense vector using normalized word and character n-grams."""
    vec = [0.0] * dim
    lowered = text.lower()
    words = re.findall(r"[a-z0-9₹]+", lowered)

    for w in words:
        digest = hashlib.md5(f"w:{w}".encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[bucket] += sign * 2.0

        # Character 3-grams for morphological/fuzzy matching
        if len(w) >= 3:
            for i in range(len(w) - 2):
                gram = w[i : i + 3]
                g_digest = hashlib.md5(f"c:{gram}".encode("utf-8")).digest()
                g_bucket = int.from_bytes(g_digest[:4], "big") % dim
                g_sign = 1.0 if (g_digest[4] & 1) == 0 else -1.0
                vec[g_bucket] += g_sign * 0.5

    norm = math.sqrt(sum(x * x for x in vec))
    if norm > 0.0:
        vec = [x / norm for x in vec]
    return vec


def get_embedding(text: str) -> list[float]:
    """Embed text via local Ollama if reachable, otherwise fall back to local n-gram vector."""
    payload = json.dumps({"model": OLLAMA_MODEL, "prompt": text}).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            embedding = data.get("embedding")
            if isinstance(embedding, list) and embedding:
                return [float(x) for x in embedding]
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        pass

    return _fallback_embedding(text)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def build_or_load_index(policies_dir: str = POLICIES_DIR, cache_path: str = CACHE_PATH) -> list[dict]:
    """Index policy .txt files using a SHA-256 hash-keyed vector cache."""
    cached_by_hash: dict[str, dict] = {}
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
                if isinstance(raw, dict):
                    cached_by_hash = raw
        except (json.JSONDecodeError, OSError):
            cached_by_hash = {}

    all_chunks = []
    if os.path.isdir(policies_dir):
        for fname in sorted(os.listdir(policies_dir)):
            if fname.endswith(".txt"):
                fpath = os.path.join(policies_dir, fname)
                with open(fpath, "r", encoding="utf-8") as f:
                    content = f.read()
                all_chunks.extend(chunk_text(content, source=fname))

    loaded_count = 0
    new_count = 0
    active_entries = []

    for chunk in all_chunks:
        text_hash = hashlib.sha256(chunk["text"].encode("utf-8")).hexdigest()
        if text_hash in cached_by_hash and "embedding" in cached_by_hash[text_hash]:
            entry = cached_by_hash[text_hash]
            entry["chunk_id"] = chunk["chunk_id"]
            entry["source"] = chunk["source"]
            loaded_count += 1
        else:
            embedding = get_embedding(chunk["text"])
            entry = {
                "hash": text_hash,
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "text": chunk["text"],
                "embedding": embedding,
            }
            cached_by_hash[text_hash] = entry
            new_count += 1
        active_entries.append(entry)

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cached_by_hash, f, indent=2)

    print(f"[RAG Cache] Loaded {loaded_count} cached chunks, embedded {new_count} new chunks.")
    return active_entries


def search_policy_docs(query: str, top_k: int = 3) -> dict:
    """Embed query and return top_k most similar policy chunks."""
    entries = build_or_load_index()
    query_vec = get_embedding(query)

    scored = []
    for entry in entries:
        score = _cosine_similarity(query_vec, entry["embedding"])
        scored.append(
            {
                "chunk_id": entry["chunk_id"],
                "source": entry["source"],
                "score": round(score, 4),
                "text": entry["text"],
            }
        )

    scored.sort(key=lambda x: x["score"], reverse=True)
    return {
        "query": query,
        "top_k": top_k,
        "matches": scored[:top_k],
    }


if __name__ == "__main__":
    print("--- Pass 1: Initial Index ---")
    build_or_load_index()
    print("\n--- Pass 2: Verify 100% Cache Hit ---")
    build_or_load_index()
    print("\n--- Sample Query ---")
    result = search_policy_docs("Can I cancel an order that is already shipped, or get a refund?", top_k=3)
    print(json.dumps(result, indent=2))
