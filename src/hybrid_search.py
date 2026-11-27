from pathlib import Path

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.bm25_search import first_correct_rank, load_json, search, tokenize
from src.vector_search import MODEL_NAME, vector_search

DATA_DIR = Path("data")
EVAL_DIR = Path("eval")
TOP_K = 3
N_CANDIDATES = 50
K_RRF = 60


def rrf(results_lists, k_rrf=K_RRF):
    """Fusionne plusieurs classements en un seul, en utilisant seulement les rangs."""
    scores = {}
    chunks_by_id = {}

    for results in results_lists:
        for rank, (chunk, _score) in enumerate(results, start=1):
            cid = chunk["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + 1 / (k_rrf + rank)
            chunks_by_id[cid] = chunk

    ranked_ids = sorted(scores, key=scores.get, reverse=True)
    return [(chunks_by_id[cid], scores[cid]) for cid in ranked_ids]


def hybrid_search(
    bm25,
    model,
    chunks,
    chunk_vectors,
    query,
    k=TOP_K,
    sector=None,
    n_candidates=N_CANDIDATES,
):
    bm25_results = search(bm25, chunks, query, k=n_candidates, sector=sector)
    bm25_results = [(c, s) for c, s in bm25_results if s > 0]

    vector_results = vector_search(
        model, chunks, chunk_vectors, query, k=n_candidates, sector=sector
    )

    fused = rrf([bm25_results, vector_results])
    return fused[:k]


def main():
    chunks = load_json(DATA_DIR / "processed" / "chunks.json")
    questions = load_json(EVAL_DIR / "questions.json")

    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    model = SentenceTransformer(MODEL_NAME)
    chunk_vectors = model.encode([c["text"] for c in chunks])

    found_count = 0
    for q in questions:
        results = hybrid_search(
            bm25, model, chunks, chunk_vectors, q["question"], sector=q.get("sector")
        )
        rank = first_correct_rank(results, q["expected_chunks"])
        is_found = rank is not None

        print(
            f"{q['id']} | secteur : {q.get('sector')} | Trouvé : {is_found} | rang : {rank}"
        )
        for chunk, score in results:
            print(f"  {chunk['chunk_id']:<16} {score:.4f}")
        print("===============================================")

        if is_found:
            found_count += 1

    print(f"Résultats trouvés (hybride) : {found_count}/{len(questions)}")


if __name__ == "__main__":
    main()
