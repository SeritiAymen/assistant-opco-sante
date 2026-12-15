# ADR 001 – Le LLM ne calcule jamais : un outil Python calcule

**Statut :** acceptée · **Date :** décembre 2026

## Contexte
Certaines questions demandent un montant, par exemple le remboursement de 3 nuits d'hôtel à Paris et de 6 repas. Un LLM génère du texte : il peut écrire 624 € au lieu de 642 € sans le signaler. Dans une décision de financement, un montant faux est l'erreur la plus grave possible, car il paraît crédible et engage l'employeur. Le calcul doit donc être exact, reproductible et vérifiable.

## Options étudiées
1. **Laisser le LLM calculer** – simple, aucune ligne de code ; mais résultat non garanti, impossible à tester, variable d'un lancement à l'autre.
2. **Laisser le LLM calculer, puis lui demander de vérifier** – réduit certaines erreurs ; mais le vérificateur est le même modèle, avec les mêmes faiblesses, et chaque vérification coûte un appel.
3. **Confier le calcul à un outil Python** – le LLM extrait les paramètres (nuits, repas, département), le code calcule ; résultat exact et testable, mais il faut écrire et maintenir l'outil.

## Décision
Option 3. L'outil `get_reimbursement` reçoit le nombre de nuits, le nombre de repas et le département, puis applique les plafonds (170 € par nuit en Paris, Hauts-de-Seine, Seine-Saint-Denis et Val-de-Marne, 150 € ailleurs, 22 € par repas). Le prompt interdit au LLM tout calcul. Pour un calcul non pris en charge par l'outil, le LLM cite les valeurs des fiches et indique que le total n'est pas calculé.

## Conséquences
**Positives**
- Total exact et identique à chaque exécution.
- Comportement couvert par des tests automatiques.
- Les paramètres sont contrôlés : département limité à 5 valeurs, nombres négatifs refusés.

**Négatives**
- Les plafonds sont écrits dans le code : ils doivent être mis à jour à chaque nouvelle version des fiches.
- Un seul type de calcul est pris en charge en v1 (hôtel et repas).
- La conversion d'une ville en département reste faite par le LLM : une ville peu connue peut être mal classée.

## Preuve
- Question de référence Q10 : 642 € (3 × 170 + 6 × 22), avec les plafonds cités et leur source.
- Question Q20 (salaire mensuel d'un apprenti) : le taux est cité, aucun montant n'est inventé, car la valeur du SMIC est absente des fiches.
- Tests pytest : Paris, autre ville, Seine-Saint-Denis, valeur négative refusée.