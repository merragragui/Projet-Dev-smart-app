"""Baseline : descripteurs de texture LBP + SVM (niveau image, sans localisation).

Entraînement sur data/yolo/images/train ; évaluation sur --split (val par défaut).
L'étiquette d'une image est la classe de sa PREMIÈRE boîte (même règle que le découpage stratifié).
Le jeu de test ne doit être évalué qu'UNE SEULE fois, à la fin.

Usage : python src/baseline.py            (validation)
        python src/baseline.py --split test
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import yaml
from skimage.feature import local_binary_pattern
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("data/yolo")
RES = Path("results")
RES.mkdir(exist_ok=True)
EXT = {".jpg", ".jpeg", ".png", ".bmp"}
P, R = 16, 2  # paramètres LBP

d = yaml.safe_load(open(ROOT / "data.yaml", encoding="utf-8"))["names"]
NAMES = [d[k] for k in sorted(d, key=int)]
CRIT = {NAMES.index("crazing"), NAMES.index("inclusion")}


def features(gray):
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)  # correction d'éclairage
    lbp = local_binary_pattern(g, P, R, method="uniform")
    h, _ = np.histogram(lbp, bins=P + 2, range=(0, P + 2), density=True)
    return np.concatenate([h, [g.mean() / 255, g.std() / 255]])


def charger(split):
    """Retourne chemins, classe de la première boîte, présence d'un défaut critique."""
    chemins, y, crit = [], [], []
    for p in sorted((ROOT / "images" / split).iterdir()):
        if p.suffix.lower() not in EXT:
            continue
        lab = ROOT / "labels" / split / f"{p.stem}.txt"
        classes = [int(x.split()[0]) for x in lab.read_text().splitlines() if x.strip()]
        if not classes:
            continue
        chemins.append(p)
        y.append(classes[0])
        crit.append(any(c in CRIT for c in classes))
    return chemins, np.array(y), np.array(crit)


def extraire(chemins):
    t0 = time.perf_counter()
    X = np.array([features(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)) for p in chemins])
    return X, (time.perf_counter() - t0) / len(chemins) * 1000


ap = argparse.ArgumentParser()
ap.add_argument("--split", default="val", choices=["val", "test"])
args = ap.parse_args()
if args.split == "test":
    print("ATTENTION : le jeu de test ne doit être évalué qu'une seule fois, à la fin du projet.")

p_tr, y_tr, _ = charger("train")
p_ev, y_ev, crit_ev = charger(args.split)
X_tr, _ = extraire(p_tr)
X_ev, ms_feat = extraire(p_ev)

sc = StandardScaler().fit(X_tr)
clf = SVC(kernel="rbf", C=10, gamma="scale").fit(sc.transform(X_tr), y_tr)
t0 = time.perf_counter()
pred = clf.predict(sc.transform(X_ev))
ms_pred = (time.perf_counter() - t0) / len(p_ev) * 1000

acc = accuracy_score(y_ev, pred)
rep = classification_report(y_ev, pred, labels=list(range(len(NAMES))), target_names=NAMES,
                            digits=3, zero_division=0, output_dict=True)
cm = confusion_matrix(y_ev, pred, labels=list(range(len(NAMES))))
rappel_crit = float(np.mean([p in CRIT for p in pred[crit_ev]])) if crit_ev.any() else float("nan")

print(f"Images : entraînement {len(p_tr)}, évaluation ({args.split}) {len(p_ev)}")
print(f"Accuracy : {acc:.3f} | F1 macro : {rep['macro avg']['f1-score']:.3f}")
print(classification_report(y_ev, pred, labels=list(range(len(NAMES))), target_names=NAMES,
                            digits=3, zero_division=0))
print("Matrice de confusion (lignes = vrai, colonnes = prédit) :\n", cm)
print(f"Rappel image sur défauts critiques : {rappel_crit:.3f}")
print(f"Temps par image : extraction {ms_feat:.2f} ms + classification {ms_pred:.3f} ms")

fig, ax = plt.subplots(figsize=(6, 5))
ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(NAMES)), NAMES, rotation=45, ha="right")
ax.set_yticks(range(len(NAMES)), NAMES)
for i in range(len(NAMES)):
    for j in range(len(NAMES)):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xlabel("Prédit")
ax.set_ylabel("Vrai")
ax.set_title(f"Baseline LBP + SVM ({args.split})")
plt.tight_layout()
plt.savefig(RES / f"baseline_{args.split}_confusion.png", dpi=120)

json.dump({"split": args.split, "n": int(len(p_ev)), "accuracy": acc,
           "f1_macro": rep["macro avg"]["f1-score"], "rappel_critique_image": rappel_crit,
           "ms_extraction": ms_feat, "ms_classification": ms_pred,
           "par_classe": {n: rep[n] for n in NAMES}},
          open(RES / f"baseline_{args.split}.json", "w", encoding="utf-8"), indent=2)
print(f"Résultats enregistrés dans {RES}/baseline_{args.split}.json")