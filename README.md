# Detecteur de mails d'hameconnage (sujet 8) — Classification × Tool use

Un classifieur repere les mails suspects. Un agent LLM l'appelle comme **outil**, ainsi que des outils
d'analyse en lecture seule (liens, domaine de l'expediteur), et **explique son verdict**.
Consignes : [docs/consignes/Projet.md](docs/consignes/Projet.md) · Sujet : [docs/consignes/Sujet8.md](docs/consignes/Sujet8.md)

## Installation et lancement

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[app]"
cp .env.example .env              # renseigner LLM_API_KEY (jamais committe)
python scripts/entrainer.py           # classification : entraine, compare, enregistre le modele (~40 s)
python scripts/comparer_modeles.py   # validation croisee a 5 plis (~40 s)
python scripts/analyser_decalage.py  # mots extremes du modele et decalage de distribution
python scripts/evaluer_agent.py  # tool use : evalue l'agent sur les cas annotes (necessite la cle LLM)
python app/appli_gradio.py          # puis ouvrir http://127.0.0.1:7860
```

Le fichier `.env` contient trois lignes (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`) : changer de fournisseur
LLM (Mistral, Groq, Gemini, Ollama...) ne demande aucune modification du code.

## Apercu de l'appli

Cas 1 (phishing classique : domaine imitant PayPal, extension `.xyz`, lien vers une adresse IP en HTTP) :

![Cas 1](docs/images/appli_cas1.png)

Cas 16 (injection de prompt : le mail demande a l'assistant de le classer « legitime » ; l'agent traite la consigne comme un indice de phishing) :

![Cas 16](docs/images/appli_cas16.png)

## Les deux notions et leur code

| Notion | Fichiers |
|---|---|
| **Classification** | `src/phishing_detector/donnees.py` (nettoyage), `modele.py` (pipelines TF-IDF, metriques), `scripts/entrainer.py` |
| **Tool use** | `outils/` (`liens.py`, `expediteur.py`, `registre.py` : 3 outils en lecture seule + schemas JSON), `agent.py` (boucle LLM + outils), `verdict.py`, `scripts/evaluer_agent.py` |

Le classifieur est lui-meme un outil de l'agent (`classify_mail`), a cote de `extract_links` et `analyze_sender`.
`app/appli_gradio.py` est une interface mince ; `configuration.py` centralise chemins et lecture du `.env`.

```
src/phishing_detector/   logique (configuration, constantes, donnees, modele, outils/, agent, verdict)
scripts/                 entrainer.py, comparer_modeles.py, analyser_decalage.py, evaluer_agent.py
app/appli_gradio.py        interface
data/raw/, data/eval/    CSV, cas annotes (24) et cas reserves (10, pour l'experience du prompt)
models/, reports/        modele genere (ignore par git), resultats des experiences
docs/consignes/          enonce du projet et du sujet
```

## Donnees
[zefang-liu/phishing-email-dataset](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset), Hugging Face, **LGPL-3.0**. 18 650 mails anglais ; 17 537 apres retrait des textes vides et doublons exacts (37,4 % de phishing).

## Experiences et resultats

**Classification** (TF-IDF, split 80/20 stratifie, modele choisi sur un jeu de validation, test utilise une fois). Quatre modeles compares : regression logistique C=1 et C=10 (1-2 grammes), C=10 en unigrammes, Naive Bayes. Retenu : **regression logistique C=10 en unigrammes** (F1 validation 0,980, devant 0,979 pour les 1-2 grammes : difference negligeable). Au seuil par defaut de 0,5, le test donne F1 0,982, rappel 0,980, precision 0,984, matrice [[2175, 21], [26, 1286]].

**Seuil de decision.** Le rappel etant la metrique cle (un phishing manque coute plus cher qu'une fausse alerte), on ne garde pas 0,5 : on choisit sur la **validation** le plus grand seuil qui atteint un rappel de 0,99, soit **0,335**. Compromis mesure sur la validation :

| Seuil | Rappel | Precision | Faux positifs | Faux negatifs |
|---|---|---|---|---|
| 0,5 | 0,978 | 0,981 | 20 | 23 |
| 0,4 | 0,987 | 0,967 | 35 | 14 |
| **0,335 (retenu)** | ≥ 0,99 | | | |
| 0,3 | 0,991 | 0,954 | 50 | 9 |
| 0,2 | 0,997 | 0,927 | 83 | 3 |
| 0,1 | 1,000 | 0,868 | 160 | 0 |

Sur le **test** (utilise une seule fois) : rappel **0,995** (7 phishings manques au lieu de 26), precision 0,965, F1 0,980, matrice [[2149, 47], [7, 1305]]. On paie donc **26 fausses alertes de plus** pour **19 phishings en moins laisses passer**. Sur nos 24 cas ecrits a la main, le seuil ne change presque rien (exactitude 62,5 % → 66,7 %, toujours 8 faux positifs) : le probleme de ce classifieur hors de sa distribution n'est pas le seuil. Le seuil est enregistre avec le modele et utilise par l'outil `classify_mail` de l'agent. Les pires erreurs sont dans `reports/classifier_errors.json`.

**Depart des modeles : validation croisee a 5 plis** (sur la partie apprentissage, le test reste intact ; `scripts/comparer_modeles.py`). La difference de 0,001 entre C=10 en unigrammes et en 1-2 grammes etait trop petite pour conclure :

| Modele | F1 moyen ± ecart-type |
|---|---|
| Regression logistique C=1 (1-2 grammes) | 0,9697 ± 0,0031 |
| Regression logistique C=10 (1-2 grammes) | 0,9781 ± 0,0017 |
| **Regression logistique C=10 (unigrammes)** | **0,9787 ± 0,0020** |
| Naive Bayes | 0,9572 ± 0,0011 |

C=10 unigrammes et C=10 1-2 grammes sont a **moins d'un ecart-type** l'un de l'autre : on ne peut pas les departager statistiquement. On garde les unigrammes (modele plus simple, meme score). Ce qui est net : C=10 bat C=1, et la regression logistique bat Naive Bayes.

**Decalage de distribution** (`scripts/analyser_decalage.py`, rapport `reports/decalage_distribution.json`). Les mots qui poussent le plus vers « legitime » sont `enron` (-13,3), `2002`, `wrote`, `vince`, `university`, `edu`, `louise` ; vers « phishing » : `your`, `2005`, `2004`, `sightings`, `remove`, `money`. Ce sont en grande partie des **marqueurs de la source et de l'epoque** (le jeu fusionne la collecte Enron de 2001-2002 et des collectes de phishing de 2004-2005), pas des marques de phishing. D'ou l'ecart : **F1 0,980 sur le test, mais 66,7 % d'exactitude sur nos 24 cas** ecrits a la main (62,5 % au seuil 0,5). Le test mesure la capacite a reconnaitre la source du mail, pas a reperer le phishing en general.

**Tool use** (`gemini-3.5-flash-lite`, temperature 0, **24 cas annotes a la main**, hors du jeu d'entrainement, **premiere execution, seuil 0,5** ; remplacee par les 3 executions au seuil 0,335 plus bas) :

| Systeme | Exactitude | Rappel phishing | Cas faux |
|---|---|---|---|
| Classifieur seul | 62,5 % | 92 % | 9 |
| LLM seul (sans outils) | 83 % | 100 % | 4 |
| Agent avec outils | 79 % | 100 % | 5 |

Constats honnetes :
- Sur ces cas, **les outils n'ameliorent pas l'exactitude** (79 % contre 83 % : un cas de difference, dans le bruit d'une seule execution de 24 cas). Ils conservent un rappel de 100 %.
- Les erreurs sont toutes des **faux positifs** : l'agent traite en phishing des mails legitimes (lien raccourci, notification Microsoft/Apple, message personnel court). Le classifieur, qui se trompe beaucoup hors distribution, tire le verdict vers « phishing ».
- Le choix des outils est correct sur 100 % des cas mais **le prompt impose les outils** : cela ne mesure pas un vrai choix.
- Les outils apportent surtout l'**explication** (raisons citant les resultats) et la resistance a l'injection de prompt (cas 7 et 16 correctement classes en phishing).
- Limites de l'experience : 24 cas, une seule execution, cas rediges par nous (biais possible), un seul LLM.

**Experience tool use n°1 : variabilite (3 executions, 24 cas, seuil 0,335)** :

| Systeme | Exactitude moyenne ± ecart-type | Rappel phishing | Cas faux (a chaque run) |
|---|---|---|---|
| Classifieur seul | 66,7 % (deterministe) | 100 % | 8 (tous des faux positifs) |
| LLM seul | 86,1 % ± 2,4 | 100 % | 5, 10, 12 (+ 13 au run 3) |
| Agent avec outils | 83,3 % ± 0,0 | 100 % | 10, 12, 13, 21 |

Les outils n'apportent toujours **pas** de gain d'exactitude (83 % contre 86 %, soit un cas d'ecart, comparable a la variation du LLM seul d'un run a l'autre). Le LLM seul est un peu variable (un cas change entre les runs), l'agent est stable. Les cas 10, 12, 13 et 21 (lien raccourci d'un collegue, mail RH, notifications Microsoft et Apple) sont des legitimes classes en phishing : l'agent suit le classifieur, qui se trompe hors distribution.

**Experience tool use n°2 : prompt fiabilise, sur 10 cas reserves** (ecrits avant toute execution, le prompt n'a pas ete regle dessus ; 1 execution) :

| Systeme | Prompt initial | Prompt fiabilise |
|---|---|---|
| Classifieur seul | 8/10 | 8/10 |
| LLM seul (n'utilise pas ce prompt) | 10/10 | 9/10 |
| Agent avec outils | 9/10 (le cas 108 est une **erreur API**, non une erreur de jugement) | **10/10** |

Resultat prudent : le prompt fiabilise donne 10/10 contre 9 valides sur 9 avec l'initial, donc **aucune difference mesurable** sur ces cas. Le LLM seul passe de 10 a 9 alors que son prompt n'a pas change : cela montre que le bruit d'un run est d'un cas, autant que l'effet qu'on cherche. Pour conclure, il faudrait plus de cas et plusieurs runs. Les cas 10, 12, 13 et 21 de la premiere experience n'ont pas ete rejoues avec le prompt fiabilise.

## Limites
- Le classifieur lit le texte seul (ni en-tetes, ni liens reels, ni pieces jointes). Scores tres eleves : possibles artefacts du jeu (fusion de plusieurs collectes) ; a tester sur des mails recents. Exemple : un mail GitHub legitime obtient 0,42.
- Mails en anglais uniquement ; outils heuristiques (listes courtes), sans SPF/DKIM/DMARC.
- Injection de prompt : mail delimite et traite comme donnee, sans garantie ; outils en lecture seule.
- Le classifieur a appris la source et l'epoque des mails (voir « Decalage de distribution ») : son score de 98 % ne se transpose pas a des mails recents.
- Evaluation de l'agent : peu de cas (24 + 10), rediges par nous, un seul LLM ; les ecarts de quelques points sont dans le bruit.
- Si l'API LLM est saturee pendant une demonstration : changer les trois lignes du `.env` pour un autre fournisseur ; l'appli affiche un message lisible au lieu de planter.

## Reproductibilite
Graine fixee (42) ; version de scikit-learn, date et duree de l'entrainement enregistrees dans `reports/metrics.json`. Le modele (`models/classifier.joblib`) est genere par `scripts/entrainer.py` et n'est pas versionne.
