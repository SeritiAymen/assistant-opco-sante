from pathlib import Path
from uuid import uuid4

import streamlit as st
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.answer import generate_answer
from src.bm25_search import load_json, tokenize
from src.config import Settings
from src.domain.exceptions import LLMError
from src.hybrid_search import hybrid_search
from src.provider.openrouter_provider import OpenRouterLLMProvider
from src.utils.logger import request_id_var, setup_logging
from src.vector_search import MODEL_NAME

CHUNKS_PATH = Path("data") / "processed" / "chunks.json"
ALL_SECTORS = "Tous les secteurs"


@st.cache_resource
def load_resources():
    """Chargé une seule fois, puis réutilisé à chaque question."""
    setup_logging()
    chunks = load_json(CHUNKS_PATH)
    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    model = SentenceTransformer(MODEL_NAME, local_files_only=True)
    vectors = model.encode([c["text"] for c in chunks], show_progress_bar=False)
    provider = OpenRouterLLMProvider(Settings())
    return chunks, bm25, model, vectors, provider


st.set_page_config(page_title="Assistant OPCO Santé", page_icon="📄")
st.title("Assistant OPCO Santé")
st.caption("Réponses fondées uniquement sur les fiches officielles de prise en charge.")

chunks, bm25, model, vectors, provider = load_resources()

sectors = sorted({c["sector"] for c in chunks})
sector_choice = st.selectbox("Secteur", [ALL_SECTORS, *sectors])
question = st.text_area("Votre question")

if st.button("Rechercher", type="primary") and question.strip():
    sector = None if sector_choice == ALL_SECTORS else sector_choice

    token = request_id_var.set(str(uuid4()))
    try:
        with st.spinner("Recherche en cours..."):
            results = hybrid_search(
                bm25, model, chunks, vectors, question, sector=sector
            )
            answer = generate_answer(provider, question, results)
    except LLMError:
        st.error(
            "Le service est momentanément indisponible. Réessayez dans un instant."
        )
        st.stop()
    finally:
        request_id_var.reset(token)

    if answer.abstained:
        st.warning(answer.answer)
    else:
        st.success(answer.answer)

        st.subheader("Sources")
        retrieved = {c["chunk_id"]: c for c, _score in results}
        for cid in answer.citations:
            c = retrieved[cid]
            label = f"{c['sector']} · mise à jour {c['updated']} · page {c['page']} · {c['section']}"
            with st.expander(label):
                st.text(c["text"])
