import csv
from pathlib import Path
from uuid import uuid4

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.agent import run_agent
from src.agent_tools import build_registry
from src.bm25_search import load_json, tokenize
from src.config import Settings
from src.domain.exceptions import LLMError
from src.provider.openrouter_provider import OpenRouterLLMProvider
from src.tool_schemas import TOOLS
from src.utils.logger import request_id_var, setup_logging
from src.vector_search import MODEL_NAME

DATA_DIR = Path("data")
EVAL_DIR = Path("eval")
RESULTS_PATH = EVAL_DIR / "results_answers.csv"

FIELDS = [
    "id",
    "category",
    "expected_behavior",
    "expected_answer",
    "answer",
    "citations",
    "abstained",
    "auto_check",
    "human_check",
]


def check_answer(answer, question):
    behavior = question["expected_behavior"]

    if behavior == "answer":
        return not answer.abstained and bool(
            set(question["expected_chunks"]) & set(answer.citations)
        )
    if behavior == "abstain":
        return answer.abstained
    if behavior == "calculation":
        return question["expected_value"] in answer.answer
    if behavior in ("no_calculation", "ambiguous"):
        return None
    raise ValueError(f"Comportement inconnu : {behavior}")


def load_done_ids(path):
    if not path.exists():
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {row["id"] for row in csv.DictReader(f)}


def append_result(path, row):
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def main():
    setup_logging()

    questions = load_json(EVAL_DIR / "questions.json")
    chunks = load_json(DATA_DIR / "processed" / "chunks.json")
    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    model = SentenceTransformer(MODEL_NAME, local_files_only=True)
    vectors = model.encode([c["text"] for c in chunks], show_progress_bar=False)
    provider = OpenRouterLLMProvider(Settings())

    done = load_done_ids(RESULTS_PATH)
    print(f"Déjà traitées : {len(done)}/{len(questions)}")

    for q in questions:
        if q["id"] in done:
            continue

        registry = build_registry(bm25, model, chunks, vectors, sector=q.get("sector"))
        token = request_id_var.set(str(uuid4()))
        try:
            answer = run_agent(provider, q["question"], registry, TOOLS)
        except LLMError:
            print(
                f"Arrêt à {q['id']} : quota atteint ou fournisseur indisponible. Relancer demain."
            )
            break
        finally:
            request_id_var.reset(token)

        auto_check = check_answer(answer, q)
        append_result(
            RESULTS_PATH,
            {
                "id": q["id"],
                "category": q["category"],
                "expected_behavior": q["expected_behavior"],
                "expected_answer": q.get("expected_answer") or "",
                "answer": answer.answer,
                "citations": ", ".join(answer.citations),
                "abstained": answer.abstained,
                "auto_check": "" if auto_check is None else auto_check,
                "human_check": "",
            },
        )
        done.add(q["id"])
        print(f"{q['id']} | auto_check : {auto_check}")

    print(f"Traitées : {len(done)}/{len(questions)}")


if __name__ == "__main__":
    main()
