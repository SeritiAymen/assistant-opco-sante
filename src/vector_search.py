import json
from pathlib import Path

from sentence_transformers import SentenceTransformer, util

DATA_DIR = Path("data")
EVAL_DIR = Path("eval")
TOP_K = 3
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def vector_search(model, chunks, chunk_vectors, query, k=TOP_K, sector=None):
    v_query = model.encode(query, show_progress_bar=False)
    scores = util.cos_sim(v_query, chunk_vectors)[0]
    ranked = scores.argsort(descending=True).tolist()

    if sector is not None:
        ranked = [i for i in ranked if chunks[i]["sector"] == sector]

    return [(chunks[i], float(scores[i])) for i in ranked[:k]]


def first_correct_rank(results, expected_chunks):
    for rank, (chunk, _score) in enumerate(results, start=1):
        if chunk["chunk_id"] in expected_chunks:
            return rank
    return None


def main():
    model = SentenceTransformer(MODEL_NAME, local_files_only=True)
    print(f"Longueur maximale lue par le modèle : {model.max_seq_length} tokens")

    chunks = load_json(DATA_DIR / "processed" / "chunks.json")
    questions = load_json(EVAL_DIR / "questions.json")

    chunk_vectors = model.encode([c["text"] for c in chunks], show_progress_bar=False)

    found_count = 0
    for q in questions:
        results = vector_search(
            model=model,
            chunks=chunks,
            chunk_vectors=chunk_vectors,
            query=q["question"],
            sector=q.get("sector"),
        )
        rank = first_correct_rank(results, q["expected_chunks"])
        is_found = rank is not None

        print(
            f"{q['id']} | secteur : {q.get('sector')} | Trouvé : {is_found} | rang : {rank}"
        )
        for c, s in results:
            print(f"  {c['chunk_id']:<16} {s:.2f}")
        print("===============================================")

        if is_found:
            found_count += 1

    print(f"Résultats trouvés : {found_count}/{len(questions)}")


if __name__ == "__main__":
    main()
