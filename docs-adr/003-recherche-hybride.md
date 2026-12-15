# ADR 003 – Recherche hybride BM25 et vectorielle, fusionnée par RRF

**Statut :** acceptée · **Date :** décembre 2026

## Contexte
L'assistant ne peut répondre correctement que si la recherche retrouve le bon passage. Les questions mélangent deux types de vocabulaire : des termes exacts et rares (« PAE », « CléA », « 2 100 heures ») et des reformulations (« hébergement » pour « nuit d'hôtel »). Une seule méthode de recherche ne couvre pas bien les deux.

## Options étudiées
1. **BM25 seul** – excellent sur les termes exacts, sans modèle ; mais il ne reconnaît pas les synonymes.
2. **Recherche vectorielle seule** – reconnaît le sens ; mais moins fiable sur les sigles rares, et dépendante de la longueur de texte lue par le modèle.
3. **Hybride, en additionnant les scores** – combine les deux ; mais les scores ne sont pas comparables (environ 30 pour BM25, environ 0,5 pour la similarité cosinus).
4. **Hybride, en fusionnant les rangs (RRF)** – combine les deux et récompense les passages bien classés par les deux méthodes.

## Décision
Option 4. Chaque méthode classe 50 candidats ; chaque passage reçoit 1 / (60 + rang) dans chaque classement, puis les points sont additionnés. Les passages sans aucun mot commun avec la question sont exclus du classement BM25. Le filtre par secteur, choisi par l'utilisateur, s'applique aux deux méthodes. Les 3 meilleurs passages sont transmis à l'agent.

Après l'évaluation v1, le modèle d'embeddings MiniLM a été remplacé par `intfloat/multilingual-e5-small`.

## Conséquences
**Positives**
- Meilleur taux de bon passage dans le top 3 que BM25 seul.
- Aucune calibration de scores à maintenir.
- Le filtre par secteur évite de mélanger les règles de fiches différentes.

**Négatives**
- Deux index à construire et à charger.
- En cas de désaccord parfaitement symétrique entre les deux méthodes, l'égalité est départagée arbitrairement.
- Sans secteur choisi, des passages proches d'autres fiches peuvent occuper tout le top 3 (observé sur une question).

## Preuve
Évaluation sur 15 questions avec un passage attendu, bon passage dans le top 3 :

| Méthode | v1 (MiniLM) | v2 (e5-small) |
|---|---|---|
| BM25 | 73 % | 73 % |
| Vectoriel | 53 % | 93 % |
| Hybride | 67 % | 87 % |

MRR de l'hybride : 0,56 en v1, 0,83 en v2. Hypothèse vérifiée : MiniLM ne lit que 128 tokens et manquait les réponses situées en fin de passage ; seul le modèle a changé entre les deux versions.
