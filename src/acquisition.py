"""Simulateur de ligne de production : rejoue des images à cadence fixe avec lot et horodatage."""
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def charger_noms(donnees):
    d = yaml.safe_load(open(Path(donnees) / "data.yaml", encoding="utf-8"))["names"]
    return [d[k] for k in sorted(d, key=int)] if isinstance(d, dict) else list(d)


def indexer(dossier_images, dossier_labels, noms):
    items = []
    for p in sorted(Path(dossier_images).iterdir()):
        if p.suffix.lower() not in EXT:
            continue
        classes = []
        if dossier_labels is not None:
            lab = Path(dossier_labels) / f"{p.stem}.txt"
            if lab.exists():
                classes = [noms[int(l.split()[0])] for l in lab.read_text().splitlines() if l.strip()]
        items.append({"chemin": str(p), "classes": classes})
    return items


class SimulateurLigne:
    """Flux déterministe (graine) : la pièce d'indice i est toujours la même, ce qui permet la reprise.

    scenario : "derive:<classe>:<piece_debut>:<proba>" -> à partir de piece_debut, la pièce est tirée
    parmi la classe donnée avec la probabilité proba (simule un outil qui s'use).
    sains : dossier d'images sans défaut (optionnel), mélangées au taux taux_sains.
    """

    def __init__(self, donnees, split, noms, taille_lot=50, cadence=0.0, seed=0,
                 scenario=None, sains=None, taux_sains=0.0):
        donnees = Path(donnees)
        self.items = indexer(donnees / "images" / split, donnees / "labels" / split, noms)
        if not self.items:
            raise FileNotFoundError(f"Aucune image dans {donnees / 'images' / split}")
        self.sains = indexer(sains, None, noms) if sains else []
        self.taux_sains = taux_sains if self.sains else 0.0
        self.par_classe = {}
        for it in self.items:
            if it["classes"]:
                self.par_classe.setdefault(it["classes"][0], []).append(it)
        self.taille_lot, self.cadence, self.seed = taille_lot, cadence, seed
        self.perm = np.random.default_rng(seed).permutation(len(self.items))
        self.scenario = None
        if scenario:
            t = scenario.split(":")
            if len(t) != 4 or t[0] != "derive" or t[1] not in self.par_classe:
                raise ValueError("scenario attendu : derive:<classe>:<piece_debut>:<proba>")
            self.scenario = (t[1], int(t[2]), float(t[3]))

    def piece(self, i):
        rng = np.random.default_rng([self.seed, i])
        if self.sains and rng.random() < self.taux_sains:
            it = self.sains[int(rng.integers(len(self.sains)))]
        elif self.scenario and i >= self.scenario[1] and rng.random() < self.scenario[2]:
            pool = self.par_classe[self.scenario[0]]
            it = pool[int(rng.integers(len(pool)))]
        else:
            it = self.items[int(self.perm[i % len(self.items)])]
        return {"index": i, "piece_id": f"P{i:06d}", "lot": f"LOT-{i // self.taille_lot + 1:03d}",
                "horodatage": datetime.now().isoformat(timespec="seconds"),
                "chemin": it["chemin"], "classe_vraie": it["classes"][0] if it["classes"] else None}

    def flux(self, n, debut=0):
        prochain = time.perf_counter()
        for i in range(debut, debut + n):
            if self.cadence > 0:
                attente = prochain - time.perf_counter()
                if attente > 0:
                    time.sleep(attente)
                prochain += 1.0 / self.cadence
            yield self.piece(i)
