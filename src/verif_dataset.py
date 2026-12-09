"""Contrôle du dataset YOLO : comptage, format des labels, doublons exacts (MD5)
et 10 images de contrôle avec les boîtes dessinées.

Usage (depuis la racine du projet) : python src/verif_dataset.py
Sorties : data/check/*.png et results/verif_dataset.txt
"""
import hashlib
import random
from pathlib import Path

import cv2
import yaml

ROOT = Path("data/yolo")
SPLITS = ("train", "val", "test")
EXT = {".jpg", ".jpeg", ".png", ".bmp"}
CHECK = Path("data/check")
RES = Path("results")
CHECK.mkdir(parents=True, exist_ok=True)
RES.mkdir(exist_ok=True)

cfg = yaml.safe_load(open(ROOT / "data.yaml", encoding="utf-8"))
names = {int(k): v for k, v in cfg["names"].items()}
rapport = []


def log(msg=""):
    print(msg)
    rapport.append(msg)


anomalies = 0
vus, doublons = {}, 0
log("=== Contrôle du dataset YOLO ===")
for s in SPLITS:
    imgs = sorted(p for p in (ROOT / "images" / s).iterdir() if p.suffix.lower() in EXT)
    labs = sorted((ROOT / "labels" / s).glob("*.txt"))
    sans_label = {p.stem for p in imgs} - {p.stem for p in labs}
    sans_image = {p.stem for p in labs} - {p.stem for p in imgs}
    invalides, vides = 0, 0
    par_classe = {i: 0 for i in names}
    for lab in labs:
        lignes = [x for x in lab.read_text().splitlines() if x.strip()]
        if not lignes:
            vides += 1
        for x in lignes:
            t = x.split()
            try:
                c = int(t[0])
                v = [float(a) for a in t[1:]]
                ok = (len(t) == 5 and c in names and all(0 <= a <= 1 for a in v)
                      and v[2] > 0 and v[3] > 0)
            except ValueError:
                ok = False
            if ok:
                par_classe[c] += 1
            else:
                invalides += 1
    for p in imgs:
        h = hashlib.md5(p.read_bytes()).hexdigest()
        if h in vus:
            doublons += 1
            log(f"  DOUBLON : {p} = {vus[h]}")
        else:
            vus[h] = p
    anomalies += len(sans_label) + len(sans_image) + invalides + vides
    log(f"[{s}] {len(imgs)} images, {len(labs)} labels, "
        f"{sum(par_classe.values())} boîtes | sans label : {len(sans_label)}, "
        f"sans image : {len(sans_image)}, lignes invalides : {invalides}, labels vides : {vides}")
    log("      boîtes par classe : " + ", ".join(f"{names[i]}={n}" for i, n in par_classe.items()))

log(f"Doublons exacts entre/dans les groupes : {doublons}")
log(f"Anomalies de format : {anomalies}")

# 10 images de contrôle avec boîtes dessinées (graine fixe)
random.seed(0)
tous = sorted(p for p in (ROOT / "images" / "train").iterdir() if p.suffix.lower() in EXT)
for p in random.sample(tous, min(10, len(tous))):
    im = cv2.imread(str(p))
    h, w = im.shape[:2]
    lab = ROOT / "labels" / "train" / f"{p.stem}.txt"
    for x in lab.read_text().splitlines():
        if not x.strip():
            continue
        c, xc, yc, bw, bh = x.split()
        xc, yc, bw, bh = (float(v) for v in (xc, yc, bw, bh))
        p1 = (int((xc - bw / 2) * w), int((yc - bh / 2) * h))
        p2 = (int((xc + bw / 2) * w), int((yc + bh / 2) * h))
        cv2.rectangle(im, p1, p2, (0, 0, 255), 2)
        cv2.putText(im, names[int(c)], (p1[0], max(12, p1[1] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    cv2.imwrite(str(CHECK / f"{p.stem}.png"), im)
log(f"10 images de contrôle écrites dans {CHECK}/ : ouvrez-les et vérifiez que les boîtes tombent sur les défauts.")

(RES / "verif_dataset.txt").write_text("\n".join(rapport), encoding="utf-8")