import json
from collections import defaultdict
from pathlib import Path

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.bm25_search import load_json, search, tokenize
from src.hybrid_search import hybrid_search
from src.vector_search import MODEL_NAME, vector_search

DATA_DIR = Path("data")
EVAL_DIR = Path("eval")
TOP_K = 3


def evaluate_question(results, question):
    """Renvoie (réussite, score réciproque) pour une question."""
    retrieved = [chunk["chunk_id"] for chunk, _score in results]
    expected = question["expected_chunks"]

    if question["category"] == "multi_passages":
        found = all(cid in retrieved for cid in expected)
        return found, 1.0 if found else 0.0

    for rank, cid in enumerate(retrieved, start=1):
        if cid in expected:
            return True, 1 / rank
    return False, 0.0


def main():
    chunks = load_json(DATA_DIR / "processed" / "chunks.json")
    questions = [
        q for q in load_json(EVAL_DIR / "questions.json") if q["expected_chunks"]
    ]

    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    model = SentenceTransformer(MODEL_NAME, local_files_only=True)
    vectors = model.encode([c["text"] for c in chunks], show_progress_bar=False)

    methods = {
        "bm25": lambda q, s: search(bm25, chunks, q, k=TOP_K, sector=s),
        "vectoriel": lambda q, s: vector_search(
            model, chunks, vectors, q, k=TOP_K, sector=s
        ),
        "hybride": lambda q, s: hybrid_search(
            bm25, model, chunks, vectors, q, k=TOP_K, sector=s
        ),
    }

    report = {}
    for name, run in methods.items():
        details = []
        for q in questions:
            found, reciprocal = evaluate_question(
                run(q["question"], q.get("sector")), q
            )
            details.append(
                {
                    "id": q["id"],
                    "category": q["category"],
                    "found": found,
                    "rr": reciprocal,
                }
            )

        by_category = defaultdict(list)
        for d in details:
            by_category[d["category"]].append(d["found"])

        report[name] = {
            "hit_at_3": sum(d["found"] for d in details) / len(details),
            "mrr": sum(d["rr"] for d in details) / len(details),
            "by_category": {
                cat: f"{sum(v)}/{len(v)}" for cat, v in by_category.items()
            },
            "failures": [d["id"] for d in details if not d["found"]],
        }

    print(f"{len(questions)} questions évaluées\n")
    print(f"{'Méthode':<10} {'Top 3':>8} {'MRR':>6}  Échecs")
    for name, r in report.items():
        print(f"{name:<10} {r['hit_at_3']:>7.0%} {r['mrr']:>6.2f}  {r['failures']}")

    print("\nPar catégorie (réussites top 3) :")
    for cat in report["hybride"]["by_category"]:
        line = " | ".join(
            f"{name} {report[name]['by_category'][cat]}" for name in report
        )
        print(f"  {cat:<20} {line}")

    output = EVAL_DIR / "results_retrieval_v2.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nRésultats enregistrés dans {output}")


if __name__ == "__main__":
    main()
