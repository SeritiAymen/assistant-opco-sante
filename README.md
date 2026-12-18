# Assistant OPCO Santé

Assistant IA qui répond aux questions sur les règles de prise en charge d'OPCO Santé en citant ses sources, qui s'abstient quand l'information est absente, et qui laisse le code calculer les montants.

**Exemple**

Question : « Quel est le montant total remboursé pour 3 nuits d'hôtel à Paris et 6 repas ? »

Réponse : **642 €**, soit 170 € par nuit et 22 € par repas [SPSTI-p7-1]. Le total est calculé par l'outil `get_reimbursement`, pas par le LLM.

## Le problème

Les règles de prise en charge d'OPCO Santé sont publiques, mais réparties dans 4 fiches (SSSMS, HP, SPSTI, hors champ conventionnel), différentes selon le secteur et mises à jour plusieurs fois par an. Un conseiller doit trouver la bonne règle, dans la bonne version, et parfois calculer un montant. Une erreur peut fausser une décision de financement.

## Les quatre garanties

| Garantie | Comment elle est assurée |
|---|---|
| Réponses sourcées | Chaque information cite son passage : document, version, page, section. Le code refuse toute citation d'un passage qui n'a pas été lu. |
| Abstention honnête | Si les fiches ne contiennent pas la réponse, l'assistant répond : « Je ne trouve pas cette information dans les documents consultés. » |
| Calcul déterministe | Le LLM identifie les paramètres. Une fonction Python, testée, calcule le montant. |
| Fiabilité mesurée | 20 questions de référence, recherche et réponses évaluées, amélioration v1 vers v2 prouvée en chiffres. |

## Résultats

### Recherche

Mesure : bon passage présent dans les 3 premiers résultats, sur les 15 questions qui ont un passage attendu.

| Méthode | v1 (MiniLM) | v2 (e5-small) | MRR v1 | MRR v2 |
|---|---|---|---|---|
| BM25 | 73 % | 73 % | 0,70 | 0,70 |
| Vectoriel | 53 % | 93 % | 0,43 | 0,87 |
| Hybride (utilisé) | 67 % | 87 % | 0,56 | 0,83 |

Hypothèse vérifiée : le modèle MiniLM ne lit que 128 tokens et manquait les réponses situées en fin de passage. Seul le modèle d'embeddings a changé entre la v1 et la v2.

### Réponses de l'agent

| Comportement | Résultat |
|---|---|
| Réponses sourcées | 11 identiques sur 12, 1 partielle |
| Abstentions | 5 sur 5 |
| Calcul par l'outil | 1 sur 1 |
| Calcul non supporté, correctement refusé | 1 sur 1 |
| Question ambiguë, secteur non précisé | Partielle |
| **Total** | **18 identiques sur 20, 2 partielles, 0 fausse** |

Aucun montant ni aucune source inventés. Vérification automatique, puis jugement humain du contenu.

## Architecture

```mermaid
flowchart LR
    subgraph OFF["Hors ligne : ingestion"]
        A["PDF officiels et manifeste"] --> B["Extraction (pdfplumber)"]
        B --> C["Provenance : hash, date, titres"]
        C --> D["Découpage : 49 passages"]
        D --> E[("chunks.json, index BM25 et vecteurs")]
    end

    subgraph ON["En ligne : à chaque question"]
        U["Interface Streamlit : secteur et question"] --> G["Agent (5 étapes maximum)"]
        G -->|search_regulations| R["Recherche hybride BM25 et vectoriel (RRF)"]
        G -->|get_reimbursement| K["Calcul Python"]
        R --> G
        K --> G
        G --> V["Validation : JSON et citations lues"]
        V --> O["Réponse sourcée ou abstention"]
    end

    E --> R
```

### Principes de conception

- Le LLM comprend la question et choisit les outils. Le code exécute, calcule et contrôle.
- Le secteur choisi par l'utilisateur est fixé par le code, jamais par le LLM.
- La boucle de l'agent est limitée à 5 étapes. Un outil en erreur devient un message pour le LLM, jamais un plantage.
- Les erreurs du fournisseur LLM sont classées en transitoires (nouvel essai avec délai croissant) ou fatales (arrêt immédiat).
- Les logs sont au format JSON, reliés par un identifiant de requête, sans secret ni contenu utilisateur.

### Décisions d'architecture
- [ADR 001 – Le LLM ne calcule jamais](docs-adr/001-calcul-deterministe.md)
- [ADR 002 – Citer seulement ce qui a été lu](docs-adr/002-citations-lues.md)
- [ADR 003 – Recherche hybride RRF](docs-adr/003-recherche-hybride.md)

## Structure du dépôt

| Élément | Rôle |
|---|---|
| `src/main.py` | Ingestion : extraction, provenance, découpage en passages |
| `src/bm25_search.py` | Recherche lexicale |
| `src/vector_search.py` | Recherche vectorielle |
| `src/hybrid_search.py` | Fusion des deux recherches (RRF) |
| `src/answer.py` | Prompt, réponse JSON validée, contrôle des citations |
| `src/agent.py` | Boucle de l'agent |
| `src/agent_tools.py` | Registre et exécution des outils |
| `src/tool_schemas.py` | Description des outils pour le LLM |
| `src/calculator.py` | Calcul des frais d'hôtel et de repas |
| `src/provider/` | Appel au LLM avec gestion des erreurs |
| `src/eval_retrieval.py` | Évaluation de la recherche |
| `src/eval_answer.py` | Évaluation des réponses |
| `app.py` | Interface Streamlit |
| `eval/` | 20 questions de référence et résultats |
| `tests/` | Tests pytest sans appel réseau |
| `data/processed/chunks.json` | Les 49 passages utilisés par l'application |

## Installation

### Prérequis

- Git
- uv
- Python 3.13 (géré par uv)
- Une clé API OpenRouter

### Installation locale

```bash
git clone https://github.com/SeritiAymen/assistant-opco-sante.git
cd assistant-opco-sante
uv sync --locked
```

uv crée automatiquement l'environnement virtuel `.venv` et installe
les dépendances verrouillées dans `uv.lock`.

Copier le fichier `.env.example` vers `.env` :

```bash
cp .env.example .env
```

Renseigner ensuite la variable `OPENROUTER_API_KEY` dans `.env`.
Ne jamais publier ce fichier.

PyTorch est configuré pour fonctionner sur CPU.
Aucune installation CUDA ni carte graphique dédiée n'est nécessaire.

### Dépendances

- `pyproject.toml` : dépendances et configuration du projet.
- `uv.lock` : versions verrouillées.
- `.python-version` : version Python de référence.
- `requirements.txt` : installation alternative et déploiement Streamlit Cloud.
- `requirements-dev.txt` : dépendances de développement pour l'installation avec pip.

## Utilisation

| Action | Commande |
|---|---|
| Lancer l'interface | `uv run --locked streamlit run app.py` |
| Refaire l'ingestion (PDF dans `data/raw/`) | `uv run --locked python -m src.main` |
| Évaluer la recherche (sans LLM) | `uv run --locked python -m src.eval_retrieval` |
| Évaluer les réponses (avec LLM, reprenable) | `uv run --locked python -m src.eval_answer` |
| Lancer les tests | `uv run --locked pytest -v` |
| Vérifier la qualité du code | `uv run --locked ruff check .` |
| Vérifier le formatage | `uv run --locked ruff format --check .` |

L'interface locale est accessible sur http://localhost:8501.

L'application déployée est privée et accessible sur invitation,
pour protéger le quota du modèle gratuit.

## Stack technique

| Brique | Outil |
|---|---|
| Extraction PDF | pdfplumber |
| Recherche lexicale | rank-bm25 |
| Embeddings | sentence-transformers, modèle `intfloat/multilingual-e5-small` (CPU) |
| LLM | OpenRouter, modèle gratuit avec appel d'outils |
| Validation | Pydantic |
| Interface | Streamlit |
| Qualité | pytest, ruff |
| Déploiement | Streamlit Community Cloud |
| Environnement Python | Python 3.13, uv |
| Gestion des dépendances | pyproject.toml, uv.lock |

## Limites connues

- Latence d'environ 20 secondes par question, car le modèle gratuit raisonne et l'agent fait plusieurs appels.
- Quota du modèle gratuit : 50 requêtes par jour.
- L'agent peut lancer plusieurs recherches avant de s'abstenir, ce qui augmente le coût.
- Une réponse peut omettre une condition attachée à un montant (observé sur 1 question).
- Sans secteur choisi, la règle d'un des 4 secteurs peut manquer.
- Le schéma de la page 7 de la fiche SSSMS est extrait dans le désordre.
- Les plafonds de calcul sont écrits dans le code et doivent être mis à jour à chaque nouvelle version des fiches.

## Pistes d'amélioration

- Ajouter les préfixes `query:` et `passage:` recommandés pour le modèle e5, puis mesurer l'effet.
- Limiter le nombre de recherches par question.
- Ajouter une règle de prompt : reprendre toutes les conditions attachées à un montant.
- Détecter automatiquement les nouvelles versions des fiches.
- Faire tester l'assistant par un conseiller OPCO Santé.

## Source des données

Les passages de `data/processed/chunks.json` sont extraits des fiches publiques « Synthèse des prises en charge » d'OPCO Santé, mises à jour d'avril à juin 2026. Leur contenu appartient à OPCO Santé. Les PDF d'origine ne sont pas inclus dans ce dépôt ; leurs références et empreintes figurent dans `sources.md`.

Ce projet est un projet personnel d'apprentissage, non affilié à OPCO Santé.