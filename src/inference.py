"""Détecteurs : YOLO (réel, CPU) et simulation (tests sans modèle)."""
import time
import zlib
from pathlib import Path

import cv2
import numpy as np


def _det(noms, cls, conf, x1, y1, x2, y2):
    return {"classe": noms[cls], "conf": float(conf), "bbox": [float(x1), float(y1), float(x2), float(y2)],
            "aire_rel": float(max(0.0, (x2 - x1) * (y2 - y1)))}


class Detecteur:
    """Enveloppe YOLO. Les coordonnées de bbox sont normalisées (0-1)."""
    nom = "yolo"

    def __init__(self, modele, imgsz=640, conf=0.05, device="cpu"):
        from ultralytics import YOLO
        self.m, self.imgsz, self.conf, self.device = YOLO(str(modele)), imgsz, conf, device

    def predire(self, image, chemin=None):
        if isinstance(image, np.ndarray) and image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        t0 = time.perf_counter()
        r = self.m.predict(image, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
        ms = (time.perf_counter() - t0) * 1000
        h, w = r.orig_shape
        noms = [r.names[i] for i in sorted(r.names)]
        dets = []
        for (x1, y1, x2, y2), c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
            dets.append(_det(noms, int(k), c, x1 / w, y1 / h, x2 / w, y2 / h))
        return dets, ms


class MockDetecteur:
    """Détecteur SIMULÉ pour tester la chaîne sans modèle : part des étiquettes avec du bruit
    (93 % de détection, 5 % de mauvaise classe, 5 % de fausses alarmes). Ne mesure rien de réel."""
    nom = "mock"

    def __init__(self, noms, seed=0):
        self.noms, self.seed = noms, seed

    def predire(self, image, chemin=None):
        rng = np.random.default_rng([self.seed, zlib.crc32(str(chemin).encode())])
        dets = []
        p = Path(str(chemin))
        lab = p.parent.parent.parent / "labels" / p.parent.name / f"{p.stem}.txt"
        if lab.exists():
            for l in lab.read_text().splitlines():
                if not l.strip():
                    continue
                c, xc, yc, w, h = l.split()
                c, xc, yc, w, h = int(c), float(xc), float(yc), float(w), float(h)
                if rng.random() < 0.93:
                    cls = c if rng.random() < 0.95 else int(rng.integers(len(self.noms)))
                    conf = float(np.clip(rng.beta(6, 2), 0.05, 0.99))
                    dets.append(_det(self.noms, cls, conf, xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2))
        if rng.random() < 0.05:
            x, y = rng.uniform(0.1, 0.6, 2)
            dets.append(_det(self.noms, int(rng.integers(len(self.noms))),
                             float(np.clip(rng.beta(2, 5), 0.05, 0.9)), x, y, x + 0.2, y + 0.2))
        return dets, float(rng.uniform(5, 10))


def creer_detecteur(type_detecteur, cfg, noms, modele=None, imgsz=None, seed=0):
    from decision import resoudre
    if type_detecteur == "mock":
        return MockDetecteur(noms, seed)
    return Detecteur(resoudre(modele or cfg["chemins"]["modele"]), imgsz or cfg["ligne"]["imgsz"],
                     cfg["ligne"]["conf_inference"])
