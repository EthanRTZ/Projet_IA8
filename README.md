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
| **Tool use** | `tools.py` (3 outils en lecture seule + schemas JSON), `agent.py` (boucle LLM + outils), `scripts/evaluate_agent.py` |

Le classifieur est lui-meme un outil de l'agent (`classify_mail`), a cote de `extract_links` et `analyze_sender`.
`app/gradio_app.py` est une interface mince ; `config.py` centralise chemins et lecture du `.env`.

```
src/phishing_detector/   logique (config, data, model, tools, agent)
scripts/                 train.py, evaluate_agent.py
app/gradio_app.py        interface
data/raw/, data/eval/    CSV et cas annotes
models/, reports/        modele genere (ignore par git), resultats des experiences
docs/consignes/          enonce du projet et du sujet
```

## Donnees
[zefang-liu/phishing-email-dataset](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset), Hugging Face, **LGPL-3.0**. 18 650 mails anglais ; 17 537 apres retrait des textes vides et doublons exacts (37,4 % de phishing).

## Experiences et resultats
**Classification** : TF-IDF (uni+bigrammes) ; regression logistique C=1 / C=10 et Naive Bayes compares sur validation ; C=10 retenu (F1 validation 0,978). Test : precision 0,989, rappel 0,983, F1 0,986 ; matrice [[2181, 15], [23, 1289]]. Metrique cle : le **rappel** (un phishing manque coute plus cher qu'une fausse alerte).
**Tool use** (`gemini-3.5-flash-lite`, 8 cas annotes a la main, temperature 0) : verdict correct **8/8** et bons outils appeles **8/8**. Les 3 outils sont appeles a chaque fois, y compris sur le cas d'injection de prompt (cas 7), que l'agent resiste a et signale comme indice de phishing. Le cas 6 (mail GitHub legitime, score classifieur 0,42) est correctement classe grace aux outils de liens et de domaine : les outils corrigent un classifieur incertain. **Prudence** : 8 cas faciles ne prouvent pas une robustesse ; l'agent appelle toujours tous les outils, donc le test ne mesure pas un vrai *choix* d'outils. A faire : agrandir a 20-30 cas pieges (phishing sans lien, mail legitime avec lien raccourci, expediteur absent, mail non anglais) et repeter plusieurs fois (variabilite du LLM).

## Limites (a completer avec vos constats)
- Le classifieur lit le texte seul (ni en-tetes, ni liens reels, ni pieces jointes). Scores tres eleves : possibles artefacts du jeu (fusion de plusieurs collectes) ; a tester sur des mails recents. Exemple : un mail GitHub legitime obtient 0,42.
- Mails en anglais uniquement ; outils heuristiques (listes courtes), sans SPF/DKIM/DMARC.
- Injection de prompt : mail delimite et traite comme donnee, sans garantie ; outils en lecture seule.
