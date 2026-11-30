import json
import time
from functools import partial

from src.answer import format_passage
from src.calculator import get_reimbursement
from src.hybrid_search import hybrid_search
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_registry(bm25, model, chunks, chunk_vectors, sector):
    return {
        "get_reimbursement": get_reimbursement,
        "search_regulations": partial(
            search_regulations,
            bm25=bm25,
            model=model,
            chunks=chunks,
            chunk_vectors=chunk_vectors,
            sector=sector,
        ),
    }


def search_regulations(query, *, bm25, model, chunks, chunk_vectors, sector):

    results = hybrid_search(
        query=query,
        bm25=bm25,
        model=model,
        chunks=chunks,
        chunk_vectors=chunk_vectors,
        sector=sector,
    )
    if not results:
        return f"Aucun passage n'a été trouvé pour {query}"
    blocks = []
    for c, _s in results:
        blocks.append(format_passage(c))
    return "\n\n".join(blocks)


def execute_tool(registry: dict, tool_name: str, arguments: dict) -> str:
    if tool_name not in registry:
        logger.warning("tool_unknown", extra={"props": {"tool_name": tool_name}})
        return f"Error: Unknown tool '{tool_name}'."

    if not isinstance(arguments, dict):
        logger.warning(
            "tool_arguments_type",
            extra={
                "props": {
                    "tool_name": tool_name,
                    "arguments_type": type(arguments).__name__,
                }
            },
        )
        return "Error: Tool arguments must be a dictionary."

    tool_function = registry[tool_name]

    start_time = time.perf_counter()
    try:
        result = tool_function(**arguments)
    except ValueError as e:
        logger.warning(
            "tool_invalid_arguments", extra={"props": {"tool_name": tool_name}}
        )
        return f"Error: {e}"
    except Exception as e:  # noqa: BLE001 - frontière : un échec d'outil devient une observation
        logger.warning(
            "tool_error",
            extra={"props": {"tool_name": tool_name, "error_type": type(e).__name__}},
        )
        return f"Error: Tool '{tool_name}' failed."
    else:
        logger.info(
            "tool_executed",
            extra={
                "props": {
                    "tool_name": tool_name,
                    "duration_ms": round((time.perf_counter() - start_time) * 1000, 2),
                }
            },
        )

    return str(result)


def handle_tool_call(registry: dict, tool_call: dict) -> dict:
    call_id = tool_call["id"]
    function_info = tool_call["function"]
    tool_name = function_info["name"]
    raw_arguments = function_info.get("arguments", "{}")
    try:
        arguments = json.loads(raw_arguments)
    except (json.JSONDecodeError, TypeError) as e:
        logger.warning(
            "tool_invalid_json",
            extra={"props": {"tool_name": tool_name, "error_type": type(e).__name__}},
        )
        result = "Error: Tool arguments must be valid JSON."
    else:
        result = execute_tool(registry, tool_name, arguments)

    return {"role": "tool", "tool_call_id": call_id, "content": result}


if __name__ == "__main__":
    from pathlib import Path

    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer

    from src.bm25_search import load_json, tokenize
    from src.vector_search import MODEL_NAME

    chunks = load_json(Path("data") / "processed" / "chunks.json")
    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    model = SentenceTransformer(MODEL_NAME, local_files_only=True)
    chunk_vectors = model.encode([c["text"] for c in chunks], show_progress_bar=False)

    registry = build_registry(bm25, model, chunks, chunk_vectors, sector=None)
    tool_call = {
        "id": "call_1",
        "type": "function",
        "function": {
            "name": "get_reimbursement",
            "arguments": '{"number_nights": -3, "number_meals": 6, "city": "Paris"}',
        },
    }
    print(handle_tool_call(registry, tool_call))
