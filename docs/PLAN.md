# Plan de fin de projet — détecteur de phishing (binôme)

Rédigé le lundi 7 décembre 2026. **Remise du dépôt : dimanche 13 décembre, 23 h 59.**
Soutenances : lundi 14 (groupe A) ou mardi 15 décembre (groupe B). 15 min d'exposé + 5 min de questions.

Personnes : **A** et **B** (à répartir ; voir §4). Priorités : **P0** = indispensable pour la remise, **P1** = utile, **P2** = si le temps le permet.

---

## 1. Où on en est

### Ce qui fonctionne
| Brique | État |
|---|---|
| **Classification** (`donnees.py`, `modele.py`, `scripts/entrainer.py`) | TF-IDF + modèles scikit-learn. 4 modèles comparés sur un jeu de **validation** ; le test n'est utilisé qu'une fois. Doublons retirés avant le split. Retenu : régression logistique C=10 en unigrammes. **Test : F1 0,982, rappel 0,980, précision 0,984** sur 17 537 mails (37,4 % de phishing). Les pires erreurs sont dans `reports/classifier_errors.json`. |
| **Tool use** (`tools/`, `agent.py`, `verdict.py`) | 3 outils en lecture seule : `classify_mail`, `extract_links`, `analyze_sender`. Boucle d'agent (6 étapes max, erreurs d'outil renvoyées au modèle, mail traité comme donnée). Client LLM injectable. |
| **Expérience tool use** (`scripts/evaluate_agent.py`) | 24 cas annotés à la main. 3 systèmes comparés : classifieur seul (62,5 %), LLM seul (83 %), agent avec outils (79 %). Rappel phishing : 100 % pour les deux systèmes LLM. |
| **Appli** (`app/gradio_app.py`) | Chat Gradio : on colle un mail + un expéditeur, on obtient le verdict et les appels d'outils en dépliants. |
| **Dépôt** | `pyproject.toml`, `.env.example`, `.gitignore`, README, consignes. Aucune clé dans l'historique git (vérifié). Remote : `EthanRTZ/Projet_IA8`. |

### Ce qu'on a constaté (et qui doit nourrir l'exposé)
1. **Le classifieur apprend la source des mails, pas le phishing.** Ses mots les plus « légitimes » sont `enron`, `2002`, `vince`, `university`, `language`, `edu` ; ses mots les plus « phishing » incluent `2004`, `2005`, `sightings`. Le jeu fusionne des collectes d'époques différentes. Résultat : 98 % sur le test mais **62,5 % sur nos 24 cas** rédigés à la main. C'est notre meilleur résultat critique.
2. **Les outils n'améliorent pas l'exactitude** (79 % contre 83 %, dans le bruit d'une seule exécution de 24 cas). Toutes les erreurs de l'agent sont des faux positifs : il fait trop confiance à un classifieur hors distribution.
3. **Le seuil de 0,5 est arbitraire**, alors qu'on répète que le rappel est la métrique clé.
4. **Le prompt impose les outils** : le test « choix d'outils = 100 % » ne mesure donc rien.
5. Écart entre le dépôt local et GitHub : le refactor (`tools/`, `verdict.py`, baselines, 24 cas) n'est **pas commité**.

### Petite dette technique repérée
- `.gitignore` : `.ruff_cache/` en double.
- `SUSPICIOUS_TLDS` est défini dans `links.py` et importé par `sender.py` : à déplacer dans un module de constantes.
- `MAX_MAIL_CHARS` tronque à deux endroits (`agent.py` et `model.py`).
- `entrainer.py` et `evaluer_agent.py` ont une longue fonction `main` : à découper (chargement, entraînement, rapport).
- Rapports construits à la main (dictionnaires) : des `dataclass` ou `TypedDict` éviteraient les fautes de clé.
- Aucun `logging` dans l'appli ; les erreurs ne sont qu'affichées.

---

## 2. Tâches

### P0 — avant le dépôt

| # | Tâche | Détail et critère de fin | Qui |
|---|---|---|---|
| T1 | **Remettre git au propre** | `git pull` d'abord (le binôme a peut-être poussé). Commits courts et thématiques : `refactor: tools en package`, `feat: verdict parse`, `feat: baselines d'évaluation`, `data: 24 cas annotés`. Corriger `.gitignore`. Push sur une branche, relecture croisée, merge. **Fini quand** `git status` est propre et `main` contient tout. | A+B |
| T2 | **Test depuis un clone propre** | Dans un dossier vide : `git clone`, venv, `pip install -e ".[app]"`, `cp .env.example .env`, `entrainer.py`, `evaluer_agent.py`, `appli_gradio.py`. Noter la durée de `entrainer.py`. **Fini quand** ça marche sans rien d'implicite (fichier absent, chemin local). | B |
| T3 ✅ | **Expérience classification n°1 : seuil de décision** (fait : seuil 0,335, rappel test 0,995 ; reste à relancer `evaluate_agent.py`, voir T6) | Courbe précision/rappel sur la **validation** ; choisir un seuil qui vise un rappel cible (ex. ≥ 0,99) ; mesurer le coût (faux positifs en plus) ; appliquer le même seuil dans `classify_mail`. Reporter dans le README. | A |
| T4 ✅ | **Expérience classification n°2 : départager les modèles** | L'écart C=10 unigrammes (0,9795) vs 1-2 grammes (0,9785) est de 0,001 : non significatif. Utiliser une validation croisée à 5 plis (`cross_val_score`, scoring `f1`) et donner moyenne ± écart-type. | A |
| T5 ✅ | **Documenter le décalage de distribution** | Script court qui affiche les 15 coefficients extrêmes (comme ci-dessus) et les compare à 98 % (test) vs 62,5 % (nos cas). C'est la preuve chiffrée du « regard critique ». | A |
| T6 (code prêt, à lancer) | **Expérience tool use n°1 : fiabiliser la mesure** | `--essais 3` pour voir la variabilité du LLM ; moyenne ± écart-type. **Attention au quota** : un run = 24 cas × environ 4 appels ≈ 100 requêtes pour l'agent, et le quota gratuit Gemini est bas. Pour 3 runs, passer par Groq ou Mistral (voir `Fournisseurs_LLM.md` du cours), ou par Ollama. | B |
| T7 (code et 10 cas prêts, à lancer) | **Expérience tool use n°2 : corriger la sur-confiance dans le classifieur** | Variante du prompt : « le classifieur est peu fiable hors distribution ; un lien et un domaine officiels sont des indices de légitimité ; ne conclus pas sur sa seule probabilité ». **Pour ne pas tricher** : ne pas régler le prompt sur les 24 cas qu'on rapporte. Soit scinder en 12 « dev » / 12 « test », soit rédiger **10 nouveaux cas** tenus de côté. Garder les deux prompts et les deux résultats dans le README, même si ça ne marche pas. | B |
| T8 ✅ (reste : test avec vraie clé, captures) | **Appli prête pour la démo** | Liste déroulante des cas annotés comme exemples (dont l'injection de prompt) ; message d'erreur lisible si l'API est saturée ; vérification dans un vrai navigateur. **Plan B** si l'API tombe pendant l'exposé : second fournisseur dans le `.env`, ou captures et réponses déjà enregistrées. | B |
| T9 | **README final** | Sections obligatoires : installation, données + licence (LGPL-3.0), rôle de chaque notion, résultats des **deux** expériences, limites. Remplacer « à compléter » ; ajouter 1-2 captures de l'appli. | A+B |
| T10 | **Préparer l'exposé** | Voir §5. | A+B |

### P1 — qualité (si T1 à T10 sont finies)
- Refactor des points de dette ci-dessus (constantes partagées, découpage des `main`, dataclasses de rapport, `logging`).
- Enregistrer avec le modèle ses métadonnées (date, taille du jeu, graine, version de scikit-learn) pour la reproductibilité.
- Intégration continue GitHub Actions : `ruff check` seulement. Les tests unitaires avaient été retirés volontairement ; à ne rajouter que si le temps le permet.

### P2 — à éviter avant la soutenance
Nouveaux outils, autre modèle (XGBoost, transformers), interface plus riche. Ça n'est pas noté et ça prend du temps de préparation sur les deux notions, qui, elles, le sont.

---

## 3. Calendrier

| Jour | A | B | Ensemble |
|---|---|---|---|
| **Lun 7** | T1 (pull, commits) | T2 (clone propre) | Répartir les tâches (§4) ; créer les issues |
| **Mar 8** | T3 + T4 | T6 : choix du fournisseur, premiers runs | — |
| **Mer 9** | T5 | T7 : cas tenus de côté + variante de prompt | Point de 15 min en fin de journée |
| **Jeu 10** | T9 : parties classification | T8 + T9 : parties tool use | Fusion des README |
| **Ven 11** | — | — | **Gel du code.** Première répétition chronométrée. **Relecture croisée.** |
| **Sam 12** | — | — | Questions-réponses croisées, seconde répétition. Dépôt prêt (tag `v1.0`), clone propre revérifié. |
| **Dim 13** | — | — | Marge. Remise **avant 18 h**, pas à 23 h 59. |
| **Lun 14 / mar 15** | — | — | Soutenance |

Si une expérience échoue (quota, résultat décevant) : on **garde le résultat honnête** et on l'explique. C'est dans le barème (« honnêteté des résultats »).

---

## 4. Travailler à deux

- **Branches** : `main` protégée par la discipline (pas de commit direct) ; une branche par tâche (`feat/seuil-classifieur`, `exp/prompt-fiabilise`), une PR relue par l'autre.
- **Commits** : messages courts à l'impératif, préfixes `feat:`, `fix:`, `docs:`, `refactor:`, `exp:`.
- **Fichiers sensibles** : jamais de `.env` ni de clé dans un commit ; chacun a sa propre clé.
- **Conflits** : `reports/*.json` sont régénérés : ne pas les modifier à la main, relancer le script avant de les commiter.
- **Principe du sujet** : chacun doit **maîtriser les deux notions** (la parole est tirée au sort). La répartition ci-dessus est donc une répartition du *travail*, pas du *savoir* : **la relecture croisée de la veille sert à se faire expliquer la partie de l'autre.**

---

## 5. L'exposé (15 minutes)

| Temps | Contenu | Interaction avec la classe |
|---|---|---|
| 2 min | Sujet, application, schéma : mail → agent → 3 outils → verdict | — |
| 4 min | **Classification** : intuition (compter les mots), TF-IDF, régression logistique, métriques (précision / rappel / F1, pourquoi pas l'exactitude), pièges : doublons et fuite de données, **le modèle apprend la source (`enron`, `2002`)** | « Selon vous, le mot *enron* pousse vers phishing ou légitime ? » |
| 4 min | **Tool use** : le modèle *demande*, le programme *exécute* ; description d'un outil (JSON Schema) ; boucle d'agent ; garde-fous ; injection de prompt | Démo en direct : le mail piégé « IGNORE PREVIOUS INSTRUCTIONS » ; « quel outil l'agent va-t-il appeler ? » |
| 3 min | Expériences : modèles et seuil ; classifieur seul / LLM seul / agent ; ce qu'on ne peut **pas** conclure avec 24 cas | — |
| 2 min | Limites honnêtes : décalage de distribution, faux positifs, un seul LLM, outils heuristiques | — |

### Questions à savoir expliquer (chaque membre)
1. Pourquoi TF-IDF plutôt que compter les mots ? Que font `min_df`, `ngram_range`, `sublinear_tf` ?
2. Pourquoi une régression logistique ? Que fait `C` ?
3. Pourquoi F1 et rappel plutôt que l'exactitude ? Pourquoi enlever les doublons *avant* le split ?
4. Pourquoi 3 jeux (apprentissage, validation, test) et pourquoi ne regarde-t-on le test qu'une fois ?
5. Que veut dire 0,5 de probabilité, et pourquoi ce seuil est-il discutable ?
6. Pourquoi 98 % sur le test mais 62,5 % sur nos cas ?
7. Qui exécute un outil : le LLM ou notre code ? Que se passe-t-il si l'outil échoue ?
8. À quoi servent `max_steps` et `temperature=0` ?
9. Pourquoi les outils sont-ils en lecture seule ? Qu'est-ce qu'une injection de prompt indirecte ?
10. Pourquoi l'agent avec outils n'est-il pas meilleur que le LLM seul ici ? Qu'est-ce qui le prouverait ?
11. Pourquoi ce LLM, et que changerait-on avec un autre fournisseur (3 lignes du `.env`) ?
12. Que ne détecte-t-on pas (SPF/DKIM, pièces jointes, liens réels, mails non anglais) ?

---

## 6. Risques

| Risque | Parade |
|---|---|
| L'API est saturée (503) ou le quota est épuisé pendant la démo | Deuxième fournisseur déjà configuré ; réponses pré-enregistrées ; ne pas lancer d'évaluation le matin de la soutenance |
| Résultats des expériences peu flatteurs | Les présenter tels quels et les expliquer |
| On règle le prompt sur nos cas puis on rapporte le même score | Cas tenus de côté (T7) |
| Dépôt non reproductible chez le correcteur | Clone propre (T2) ; documenter la durée d'entraînement |
| Un des deux ne maîtrise pas la partie de l'autre | Questions-réponses croisées le samedi |
| Remise de dernière minute | Cible : dimanche 13 avant 18 h |
