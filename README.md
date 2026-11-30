# Detecteur de mails d'hameconnage (sujet 8) — Classification × Tool use

Un classifieur repere les mails suspects. Un agent LLM l'appelle comme **outil**, ainsi que des outils
d'analyse en lecture seule (liens, domaine de l'expediteur), et **explique son verdict**.
Consignes : [docs/consignes/Projet.md](docs/consignes/Projet.md) · Sujet : [docs/consignes/Sujet8.md](docs/consignes/Sujet8.md)

## Installation et lancement

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[app,dev]"   # app = Gradio
cp .env.example .env              # renseigner LLM_API_KEY (jamais committe)
python scripts/train.py           # entraine, compare, enregistre models/ et reports/metrics.json
python scripts/evaluate_agent.py  # experience tool use -> reports/agent_eval.json
python app/gradio_app.py       # puis ouvrir http://127.0.0.1:7860
pytest                            # tests unitaires (sans reseau ni cle)
```

## Architecture

```
Projet_IA8/
├── pyproject.toml            dependances, config pytest/ruff, package installable
├── .env.example  .gitignore  secrets hors du depot
├── src/phishing_detector/    LOGIQUE METIER (aucune dependance a Gradio)
│   ├── config.py             chemins, constantes, LLMSettings (lit .env)
│   ├── data.py               chargement + nettoyage (doublons, vides, troncature)
│   ├── model.py              pipelines candidats, metriques, save/load (cache)
│   ├── training.py           split train/validation/test, choix du modele
│   ├── tools/
│   │   ├── links.py          analyse des liens (fonction pure)
│   │   ├── sender.py         analyse du domaine expediteur (fonction pure)
│   │   └── registry.py       Tool = schema JSON + fonction ; run_tool() ; classify_mail
│   ├── agent.py              PhishingAgent : boucle LLM + outils, client injecte
│   └── evaluation.py         experience sur cas annotes
├── scripts/                  points d'entree CLI (train.py, evaluate_agent.py)
├── app/gradio_app.py         interface Gradio : couche mince au-dessus du package
├── tests/                    pytest, faux client LLM
├── data/raw/                 Phishing_Email.csv (HF zefang-liu, LGPL-3.0)
├── data/eval/                annotated_cases.json (cas annotes a la main)
├── models/                   classifier.joblib (genere, ignore par git)
├── reports/                  metrics.json, agent_eval.json (resultats des experiences)
└── docs/                     consignes, cours et TP copies de IA_BUT3
```

### Pourquoi cette organisation
- **Separation des responsabilites** : donnees, modele, outils, agent, interface sont des modules distincts. L'interface n'appelle que le package ; on pourrait la remplacer par Streamlit ou FastAPI sans toucher a la logique.
- **Package `src/` installable** (`pip install -e .`) : imports stables, pas de `sys.path` bricole, memes imports dans scripts, app et tests.
- **Entrainement hors de l'appli** (exigence du sujet) : `scripts/train.py` produit `models/classifier.joblib`, charge une seule fois (`lru_cache`) ; l'appli ne reentraine jamais.
- **Outils = fonctions pures** (texte -> dict) separees de leur description pour le LLM : testables sans LLM, en lecture seule (moindre privilege face a l'injection de prompt). Le registre est le seul endroit a modifier pour ajouter un outil.
- **Injection de dependance du client LLM** : l'agent recoit son client ; les tests utilisent un faux client scripte (deterministe, gratuit, sans cle).
- **Configuration en un point** (`config.py`) : chemins et secrets ne sont pas disperses ; aucune cle dans le code (`.env` ignore, `.env.example` fourni).
- **Rigueur experimentale** : doublons retires avant le split (pas de fuite), modele choisi sur validation, test utilise une seule fois, resultats ecrits dans `reports/`.
- **Donnees et resultats separes du code** (`data/`, `models/`, `reports/`) : reproductibilite, et le binaire du modele n'est pas versionne.

## Donnees
[zefang-liu/phishing-email-dataset](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset), Hugging Face, **LGPL-3.0**. 18 650 mails anglais ; 17 537 apres retrait des textes vides et doublons exacts (37,4 % de phishing).

## Experiences et resultats
**Classification** : TF-IDF (uni+bigrammes) ; regression logistique C=1 / C=10 et Naive Bayes compares sur validation ; C=10 retenu (F1 validation 0,978). Test : precision 0,989, rappel 0,983, F1 0,986 ; matrice [[2181, 15], [23, 1289]]. Metrique cle : le **rappel** (un phishing manque coute plus cher qu'une fausse alerte).
**Tool use** (`gemini-3.5-flash-lite`, 8 cas annotes a la main, temperature 0) : verdict correct **8/8** et bons outils appeles **8/8**. Les 3 outils sont appeles a chaque fois, y compris sur le cas d'injection de prompt (cas 7), que l'agent resiste a et signale comme indice de phishing. Le cas 6 (mail GitHub legitime, score classifieur 0,42) est correctement classe grace aux outils de liens et de domaine : les outils corrigent un classifieur incertain. **Prudence** : 8 cas faciles ne prouvent pas une robustesse ; l'agent appelle toujours tous les outils, donc le test ne mesure pas un vrai *choix* d'outils. A faire : agrandir a 20-30 cas pieges (phishing sans lien, mail legitime avec lien raccourci, expediteur absent, mail non anglais) et repeter plusieurs fois (variabilite du LLM).

## Limites (a completer avec vos constats)
- Le classifieur lit le texte seul (ni en-tetes, ni liens reels, ni pieces jointes). Scores tres eleves : possibles artefacts du jeu (fusion de plusieurs collectes) ; a tester sur des mails recents. Exemple : un mail GitHub legitime obtient 0,42.
- Mails en anglais uniquement ; outils heuristiques (listes courtes), sans SPF/DKIM/DMARC.
- Injection de prompt : mail delimite et traite comme donnee, sans garantie ; outils en lecture seule.
