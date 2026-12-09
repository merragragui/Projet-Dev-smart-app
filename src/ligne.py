"""Agent complet sur flux simulé : image -> détection -> décision -> tri -> base -> alertes.

Exemples (depuis la racine du projet) :
  python src/ligne.py --n 300 --reset
  python src/ligne.py --n 600 --reset --scenario derive:scratches:300:0.35   # simule un outil qui s'use
  python src/ligne.py --detector mock --n 100 --reset                          # test sans modèle
"""
import argparse
import logging
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import acquisition, analytics, decision, inference, preprocessing, storage  # noqa: E402

log = logging.getLogger("ligne")


def traiter_piece(piece, detecteur, cfg, clahe=False):
    """Une pièce : jamais d'exception vers l'appelant. En cas d'erreur -> CONTRÔLE MANUEL."""
    t0 = time.perf_counter()
    erreur, dets, ms_inf = None, [], 0.0
    img = cv2.imread(piece["chemin"])
    if img is None:
        erreur = "erreur_lecture"
    else:
        try:
            if clahe:
                img = preprocessing.clahe(img)
            dets, ms_inf = detecteur.predire(img, piece["chemin"])
        except Exception as e:  # noqa: BLE001
            erreur = f"erreur_modele: {e}"
    if erreur:
        log.error("%s : %s", piece["piece_id"], erreur)
        res = {"decision": decision.MANUEL, "gravite_max": "inconnue", "raisons": [erreur], "defauts": []}
    else:
        res = decision.decider(dets, cfg)
    return res, ms_inf, (time.perf_counter() - t0) * 1000, erreur


def verifier_derive(conn, cfg, idx):
    al = cfg["alertes"]
    types = analytics.types_par_piece(storage.lire_pieces(conn))
    causes = {c: v.get("cause") for c, v in cfg["classes"].items()}
    nouvelles = []
    for a in analytics.detecter_derive(types, list(cfg["classes"]), al["ref_n"], al["fenetre"],
                                       al["z"], al["delta_min"], causes):
        derniere = storage.derniere_alerte_idx(conn, a["type_defaut"])
        if derniere is None or idx - derniere >= al["fenetre"]:      # pas de répétition à chaque contrôle
            a.update(idx=idx, horodatage=datetime.now().isoformat(timespec="seconds"))
            storage.inserer_alerte(conn, a)
            log.warning("ALERTE DÉRIVE : %s", a["message"])
            nouvelles.append(a)
    return nouvelles


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--donnees", default=None, help="dossier YOLO (défaut : config)")
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--n", type=int, default=300, help="nombre de pièces")
    p.add_argument("--cadence", type=float, default=0.0, help="pièces/s (0 = le plus vite possible)")
    p.add_argument("--detector", default="yolo", choices=["yolo", "mock"])
    p.add_argument("--modele", default=None)
    p.add_argument("--imgsz", type=int, default=None)
    p.add_argument("--clahe", action="store_true", help="applique CLAHE avant l'inférence")
    p.add_argument("--scenario", default=None, help="derive:<classe>:<piece_debut>:<proba>")
    p.add_argument("--sains", default=None, help="dossier d'images sans défaut (optionnel)")
    p.add_argument("--taux-sains", type=float, default=0.0)
    p.add_argument("--db", default=None)
    p.add_argument("--sorties", default=None)
    p.add_argument("--sans-copie", action="store_true", help="ne copie pas les images triées")
    p.add_argument("--reset", action="store_true", help="repart de zéro (efface base et dossiers de tri)")
    p.add_argument("--reprendre", action="store_true", help="reprend après la dernière pièce enregistrée")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--silencieux", action="store_true")
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    cfg = decision.charger_config(a.config)
    donnees = decision.resoudre(a.donnees or cfg["chemins"]["donnees"])
    db = decision.resoudre(a.db or cfg["chemins"]["db"])
    sorties = decision.resoudre(a.sorties or cfg["chemins"]["sorties"])
    logs = decision.resoudre(cfg["chemins"]["logs"])
    logs.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(logs / "ligne.log", encoding="utf-8"),
                                  logging.StreamHandler()] if not a.silencieux else
                        [logging.FileHandler(logs / "ligne.log", encoding="utf-8")], force=True)

    if a.reset:
        for f in (db, Path(str(db) + "-wal"), Path(str(db) + "-shm")):
            f.unlink(missing_ok=True)
        shutil.rmtree(sorties, ignore_errors=True)
    conn = storage.connecter(db)
    debut = storage.dernier_index(conn) + 1
    if debut > 0 and not a.reprendre:
        sys.exit(f"La base contient déjà {debut} pièces : utilisez --reset (repartir de zéro) ou --reprendre.")

    noms = acquisition.charger_noms(donnees)
    detecteur = inference.creer_detecteur(a.detector, cfg, noms, a.modele, a.imgsz, a.seed)
    ligne = acquisition.SimulateurLigne(donnees, a.split, noms, cfg["ligne"]["taille_lot"], a.cadence,
                                        a.seed, a.scenario, decision.resoudre(a.sains) if a.sains else None,
                                        a.taux_sains)
    for dossier in decision.DOSSIERS.values():
        (sorties / dossier).mkdir(parents=True, exist_ok=True)

    log.info("Démarrage : %d pièces (%s, détecteur %s, seuils conf_min=%.2f conf_haute=%.2f)",
             a.n, a.split, detecteur.nom, cfg["decision"]["conf_min"], cfg["decision"]["conf_haute"])
    t_debut, ms_tot, compte = time.perf_counter(), [], {}
    for piece in ligne.flux(a.n, debut):
        res, ms_inf, ms_total, erreur = traiter_piece(piece, detecteur, cfg, a.clahe)
        if not a.sans_copie and erreur != "erreur_lecture":
            dest = sorties / decision.DOSSIERS[res["decision"]] / f"{piece['piece_id']}_{Path(piece['chemin']).name}"
            shutil.copy2(piece["chemin"], dest)
        storage.inserer_piece(conn, piece, res, ms_inf, ms_total, erreur)
        storage.maj_lot(conn, piece["lot"], cfg["ligne"]["taille_lot"],
                        cfg["decision"]["lot_taux_rejet_validation"], piece["horodatage"])
        if (piece["index"] + 1) % cfg["alertes"]["frequence"] == 0:
            verifier_derive(conn, cfg, piece["index"])
        compte[res["decision"]] = compte.get(res["decision"], 0) + 1
        ms_tot.append(ms_total)
        if not a.silencieux:
            print(f"{piece['piece_id']} {piece['lot']} {decision.LIBELLES[res['decision']]:16s} "
                  f"{res['raisons'][0]} ({ms_total:.0f} ms)")

    duree = time.perf_counter() - t_debut
    resume = {"pieces": len(ms_tot), "decisions": compte, "duree_s": duree,
              "cadence_reelle": len(ms_tot) / duree if duree else 0.0,
              "latence_moyenne_ms": float(np.mean(ms_tot)) if ms_tot else 0.0,
              "latence_p95_ms": float(np.percentile(ms_tot, 95)) if ms_tot else 0.0}
    log.info("Terminé : %s", resume)
    conn.close()
    return resume


if __name__ == "__main__":
    main()
