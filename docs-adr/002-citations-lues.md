# ADR 002 – Citer seulement ce qui a été lu, sinon s'abstenir

**Statut :** acceptée · **Date :** décembre 2026

## Contexte
La valeur de l'assistant repose sur des réponses vérifiables : un conseiller doit pouvoir retrouver la règle dans la fiche d'origine. Or un LLM peut citer une source plausible qu'il n'a jamais lue, ou répondre de mémoire sans source. Une citation inventée est plus dangereuse qu'une absence de réponse, car elle donne une fausse impression de fiabilité.

## Options étudiées
1. **Faire confiance au prompt** – simple ; mais aucune garantie, et les réponses varient d'un lancement à l'autre.
2. **Afficher les passages trouvés sans contrôler les citations** – transparent ; mais rien n'empêche le LLM de citer autre chose ou de ne rien citer.
3. **Contrôler les citations dans le code** – le code compare chaque citation aux passages réellement renvoyés par la recherche ; en cas d'écart, il redemande, puis s'abstient.

## Décision
Option 3. Le LLM répond dans un format JSON validé par Pydantic : `answer`, `citations`, `abstained`. Le code refuse :
- une citation d'un passage qui n'a pas été renvoyé par la recherche ;
- une réponse sans aucune citation ;
- une abstention qui cite des sources.

Le LLM a un nouvel essai, avec l'erreur expliquée, dans la limite de 5 étapes. Au-delà, le code renvoie une abstention : « Je ne trouve pas cette information dans les documents consultés. »

## Conséquences
**Positives**
- Aucune source inventée ne peut atteindre l'utilisateur, quel que soit le modèle.
- Chaque réponse affiche des sources dépliables : secteur, mise à jour, page, section, passage.
- Le comportement est garanti par le code, pas seulement demandé dans le prompt.

**Négatives**
- Quelques abstentions supplémentaires quand le LLM se trompe deux fois.
- Les nouveaux essais augmentent la latence et le coût.
- Le contrôle vérifie que la source a été lue, pas que la réponse en reprend fidèlement le contenu : ce point est jugé par l'évaluation humaine.

## Preuve
- Évaluation sur 20 questions : 0 source inventée, 5 abstentions correctes sur 5.
- En conditions réelles (question Q8), une abstention incohérente a été refusée, puis corrigée par le LLM.
- Tests avec un faux LLM : citation non lue refusée puis corrigée, réponse sans source refusée, plafond d'étapes respecté.