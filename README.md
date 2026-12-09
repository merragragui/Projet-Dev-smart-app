# Projet 22 : Agent de contrôle qualité visuel (acier laminé, NEU-DET)

Groupe 5IADO G2 : Omar TAZI, Meriam ERRAGRAGUI, Wissal LAMHAL.

Un agent qui, pour chaque pièce (flux simulé à partir d'images), détecte et classe les défauts de surface
(YOLOv8n), décide ACCEPTER / CONTRÔLE MANUEL / REJETER selon une grille de gravité, trie les pièces, enregistre
tout en base SQLite, calcule des statistiques par lot et alerte quand un type de défaut dérive.

## Installation

```
python -m venv venv
venv\Scripts\activate            # Windows (source venv/bin/activate sous Linux/Mac)
pip install -r requirements.txt
```

**Données** : télécharger « NEU surface defect database » sur Kaggle, la placer dans `data/raw/NEU-DET/`, puis :
`python src/eda.py` puis `python src/prepare_yolo.py` (crée `data/yolo/`).
**Modèle** : placer `best.pt` (entraîné avec `notebooks/train_yolo_colab.ipynb`) dans `models/`.

## Utilisation (depuis la racine du projet)

| Étape | Commande |
|---|---|
| Vérifier le dataset | `python src/verif_dataset.py` |
| Baseline LBP + SVM | `python src/baseline.py` |
| Latence CPU | `python src/latence.py --imgsz 640 416 320` |
| **Calibrer les seuils (validation)** | `python src/evaluation.py --split val --calibrer --appliquer` |
| **Robustesse à l'éclairage** | `python src/evaluation.py --split val --eclairage` |
| **Faire tourner la ligne simulée** | `python src/ligne.py --n 300 --reset` |
| **Simuler une dérive (outil usé)** | `python src/ligne.py --n 600 --reset --scenario derive:scratches:300:0.35` |
| **Tableau de bord** | `streamlit run dashboard/app.py` |
| Tests | `python -m pytest -q tests` |
| Évaluation finale (UNE fois) | `python src/evaluation.py --split test` |

`--detector mock` remplace YOLO par un détecteur **simulé** : uniquement pour tester la chaîne, il ne mesure rien.

## Architecture

```
images → acquisition (simulateur) → préparation → détecteur YOLO → moteur de décision → tri accepte/ manuel/ rejete/
                                                                          ↓
                         dashboard Streamlit ← analytics (lots, Pareto, dérive) ← SQLite (pièces, alertes, lots)
```

| Module | Rôle |
|---|---|
| `src/acquisition.py` | Flux simulé : lots, horodatage, cadence, scénario de dérive, reprise |
| `src/preprocessing.py` | CLAHE et dégradations d'éclairage (±30 %, ombre, flou) |
| `src/inference.py` | Détecteur YOLO (CPU) et détecteur simulé |
| `src/decision.py` | Grille de gravité, seuils, règles de décision |
| `src/storage.py` | Base SQLite |
| `src/analytics.py` | Taux par lot, Pareto, carte de contrôle, détection de dérive |
| `src/ligne.py` | Orchestration de bout en bout, gestion d'erreurs, reprise |
| `src/evaluation.py` | Évaluation au niveau décision, calibration, robustesse |
| `dashboard/app.py` | Tableau de bord et validation humaine des lots |
| `configs/config.yaml` | Gravités, seuils, alertes, chemins |

## Règles de décision

| Défaut détecté (conf ≥ `conf_min`) | Décision |
|---|---|
| Critique (crazing, inclusion), conf ≥ `conf_haute` | REJETER |
| Critique, conf entre `conf_min` et `conf_haute` | CONTRÔLE MANUEL |
| Majeur (pitted_surface, rolled-in_scale) | CONTRÔLE MANUEL |
| Mineur (scratches, patches) petit | ACCEPTER et signaler |
| Mineur couvrant plus de 15 % de l'image | CONTRÔLE MANUEL |
| Aucun défaut / image illisible / erreur du modèle | ACCEPTER / CONTRÔLE MANUEL / CONTRÔLE MANUEL |

Le rejet définitif d'un lot dont le taux de rejet dépasse 30 % attend une validation humaine (dashboard).

## Limites connues

- Le flux est simulé : pas de caméra ni d'éclairage contrôlé réels.
- NEU-DET ne contient que des pièces défectueuses : les faux rejets sur pièces saines ne sont mesurables qu'avec
  des images saines (`--sains dossier`).
- La gravité est définie par notre grille métier, pas fournie par le dataset.
- Le jeu de test n'est évalué qu'une seule fois, seuils figés.
