"""Mesure de la latence d'inférence YOLO sur CPU (moyenne, p50, p95, cadence).

Usage : python src/latence.py
        python src/latence.py --imgsz 640 416 320 --n 100
Le temps total inclut la lecture de l'image sur le disque ; result.speed détaille
prétraitement / inférence / post-traitement.
"""
import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/best.pt")
ap.add_argument("--split", default="val", choices=["train", "val", "test"])
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--imgsz", type=int, nargs="+", default=[640])
args = ap.parse_args()

fichiers = sorted(f for f in glob.glob(f"data/yolo/images/{args.split}/*.*")
                  if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))[:args.n]
modele = YOLO(args.model)
Path("results").mkdir(exist_ok=True)
sortie = {}

for sz in args.imgsz:
    for f in fichiers[:5]:  # échauffement
        modele.predict(f, device="cpu", imgsz=sz, verbose=False)
    tot, pre, inf, post = [], [], [], []
    for f in fichiers:
        t0 = time.perf_counter()
        r = modele.predict(f, device="cpu", imgsz=sz, verbose=False)[0]
        tot.append((time.perf_counter() - t0) * 1000)
        pre.append(r.speed["preprocess"])
        inf.append(r.speed["inference"])
        post.append(r.speed["postprocess"])
    res = {"n": len(fichiers), "moyenne_ms": float(np.mean(tot)),
           "p50_ms": float(np.percentile(tot, 50)), "p95_ms": float(np.percentile(tot, 95)),
           "pretraitement_ms": float(np.mean(pre)), "inference_ms": float(np.mean(inf)),
           "postraitement_ms": float(np.mean(post)), "cadence_pieces_s": float(1000 / np.mean(tot))}
    sortie[str(sz)] = res
    print(f"imgsz={sz} : moyenne {res['moyenne_ms']:.1f} ms | p50 {res['p50_ms']:.1f} | "
          f"p95 {res['p95_ms']:.1f} | cadence ≈ {res['cadence_pieces_s']:.1f} pièces/s "
          f"(prétraitement {res['pretraitement_ms']:.1f} + inférence {res['inference_ms']:.1f} "
          f"+ post {res['postraitement_ms']:.1f} ms)")
    print("   objectif p95 < 100 ms :", "ATTEINT" if res["p95_ms"] < 100 else "NON atteint")

json.dump(sortie, open("results/latence.json", "w", encoding="utf-8"), indent=2)
print("Résultats enregistrés dans results/latence.json")