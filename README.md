# Detecteur de mails d'hameconnage (sujet 8) — Classification × Tool use

Un classifieur repere les mails suspects. Un agent LLM l'appelle comme **outil**, ainsi que des outils
d'analyse en lecture seule (liens, domaine de l'expediteur), et **explique son verdict**.
Consignes : [docs/consignes/Projet.md](docs/consignes/Projet.md) · Sujet : [docs/consignes/Sujet8.md](docs/consignes/Sujet8.md)

## Installation et lancement

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[app]"
cp .env.example .env              # renseigner LLM_API_KEY (jamais committe)
python scripts/train.py           # classification : entraine, compare, enregistre le modele
python scripts/evaluate_agent.py  # tool use : evalue l'agent sur les cas annotes
python app/gradio_app.py          # puis ouvrir http://127.0.0.1:7860
```

## Les deux notions et leur code

| Notion | Fichiers |
|---|---|
| **Classification** | `src/phishing_detector/data.py` (nettoyage), `model.py` (pipelines TF-IDF, metriques), `scripts/train.py` |
| **Tool use** | `tools/` (`links.py`, `sender.py`, `registry.py` : 3 outils en lecture seule + schemas JSON), `agent.py` (boucle LLM + outils), `verdict.py`, `scripts/evaluate_agent.py` |

Le classifieur est lui-meme un outil de l'agent (`classify_mail`), a cote de `extract_links` et `analyze_sender`.
`app/gradio_app.py` est une interface mince ; `config.py` centralise chemins et lecture du `.env`.

```
src/phishing_detector/   logique (config, data, model, tools/, agent, verdict)
scripts/                 train.py, evaluate_agent.py
app/gradio_app.py        interface
data/raw/, data/eval/    CSV et cas annotes
models/, reports/        modele genere (ignore par git), resultats des experiences
docs/consignes/          enonce du projet et du sujet
```

## Donnees
[zefang-liu/phishing-email-dataset](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset), Hugging Face, **LGPL-3.0**. 18 650 mails anglais ; 17 537 apres retrait des textes vides et doublons exacts (37,4 % de phishing).

## Experiences et resultats

**Classification** (TF-IDF, split 80/20 stratifie, modele choisi sur un jeu de validation, test utilise une fois). Quatre modeles compares : regression logistique C=1 et C=10 (1-2 grammes), C=10 en unigrammes, Naive Bayes. Retenu : **regression logistique C=10 en unigrammes** (F1 validation 0,980, devant 0,979 pour les 1-2 grammes : difference negligeable). Test : F1 0,982, rappel 0,980, precision 0,984, matrice [[2175, 21], [26, 1286]]. Metrique cle : le **rappel** (un phishing manque coute plus cher qu'une fausse alerte). Les pires erreurs sont dans `reports/classifier_errors.json`.

**Tool use** (`gemini-3.5-flash-lite`, temperature 0, **24 cas annotes a la main**, hors du jeu d'entrainement, 1 execution) :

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

## Limites (a completer avec vos constats)
- Le classifieur lit le texte seul (ni en-tetes, ni liens reels, ni pieces jointes). Scores tres eleves : possibles artefacts du jeu (fusion de plusieurs collectes) ; a tester sur des mails recents. Exemple : un mail GitHub legitime obtient 0,42.
- Mails en anglais uniquement ; outils heuristiques (listes courtes), sans SPF/DKIM/DMARC.
- Injection de prompt : mail delimite et traite comme donnee, sans garantie ; outils en lecture seule.
