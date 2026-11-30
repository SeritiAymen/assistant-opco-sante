TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_reimbursement",
            "description": (
                "Calcule le remboursement maximal des frais d'hôtel et de repas d'un stagiaire, "
                "selon les plafonds d'OPCO Santé : 170 € par nuit en Paris, Hauts-de-Seine, "
                "Seine-Saint-Denis et Val-de-Marne, 150 € par nuit ailleurs, 22 € par repas. "
                "À utiliser dès qu'un total doit être calculé. Ne calcule jamais toi-même."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "number_nights": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Nombre de nuits d'hôtel.",
                    },
                    "number_meals": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Nombre de repas.",
                    },
                    "city": {
                        "type": "string",
                        "enum": [
                            "Paris",
                            "Hauts-de-Seine",
                            "Seine-Saint-Denis",
                            "Val-de-Marne",
                            "Autre",
                        ],
                        "description": (
                            "Département du lieu de stage. Convertis la ville indiquée dans son département "
                            "(exemples : Montreuil ou Saint-Denis → Seine-Saint-Denis, "
                            "Boulogne-Billancourt → Hauts-de-Seine). "
                            "Pour toute ville hors de ces 4 départements, utilise « Autre »."
                        ),
                    },
                },
                "required": ["number_nights", "number_meals", "city"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_regulations",
            "description": (
                "Recherche les règles de prise en charge dans les fiches officielles d'OPCO Santé "
                "(alternance, plan de développement des compétences, frais, fonds de branche...). "
                "Renvoie les passages les plus pertinents, chacun avec son chunk_id. "
                "À utiliser avant toute réponse, pour trouver et citer la règle applicable."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "Ce que tu cherches, formulé en français avec les mots-clés importants. "
                            "Exemple : « plafond nuit d'hôtel Paris »."
                        ),
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
]
