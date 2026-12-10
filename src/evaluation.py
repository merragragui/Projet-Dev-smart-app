"""Évaluation au niveau DÉCISION (ce que fait réellement l'agent), calibration des seuils, robustesse.

  python src/evaluation.py --split val --calibrer --appliquer   # choisit conf_min / conf_haute sur la VALIDATION
  python src/evaluation.py --split val --eclairage              # robustesse (±30 %, ombre, flou) + effet de CLAHE
  python src/evaluation.py --split test                         # mesure finale : UNE SEULE FOIS, seuils figés

Décision attendue d'après les étiquettes : critique -> REJETER, majeur -> MANUEL, sinon ACCEPTER.
Mesures clés : fuite critique (pièce à rejeter acceptée), rappel de rejet, sur-rejet, taux de contrôle manuel.
Le détecteur mAP/AP par classe est évalué dans le notebook Colab (model.val).
"""
import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path

import cv2
import matplotlib
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import acquisition, decision, inference, preprocessing  # noqa: E402
from decision import ACCEPTER, MANUEL, REJETER  # noqa: E402

LABELS = [ACCEPTER, MANUEL, REJETER]


def lister(donnees, split, noms, sains=None):
    items = acquisition.indexer(Path(donnees) / "images" / split, Path(donnees) / "labels" / split, noms)
    if sains:
        items += acquisition.indexer(sains, None, noms)          # sans étiquette -> pièce saine
    return items


def detections(items, detecteur, transformation, tag, refaire):
    cache = decision.resoudre("results") / f"cache_dets_{tag}.json"
    if cache.exists() and not refaire:
        return json.load(open(cache, encoding="utf-8"))
    out = []
    for i, it in enumerate(items):
        img = cv2.imread(it["chemin"])
        if transformation:
            img = transformation(img)
        dets, ms = detecteur.predire(img, it["chemin"])
        out.append({"chemin": it["chemin"], "dets": dets, "ms": ms})
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(items)} images")
    cache.parent.mkdir(exist_ok=True)
    json.dump(out, open(cache, "w", encoding="utf-8"))
    return out


def metriques(gt, pred):
    cm = {a: {b: 0 for b in LABELS} for a in LABELS}
    for g, p in zip(gt, pred):
        cm[g][p] += 1
    n, n_rej = len(gt), sum(g == REJETER for g in gt)
    non_rej = n - n_rej
    div = lambda a, b: a / b if b else float("nan")          # noqa: E731
    return {"n": n, "n_a_rejeter": n_rej, "matrice": cm,
            "fuite_critique": div(cm[REJETER][ACCEPTER], n_rej),          # pièce à rejeter ACCEPTÉE (pire erreur)
            "rappel_rejet": div(cm[REJETER][REJETER], n_rej),
            "rappel_non_accepte": div(n_rej - cm[REJETER][ACCEPTER], n_rej),  # rejetée OU envoyée en manuel
            "sur_rejet": div(cm[ACCEPTER][REJETER] + cm[MANUEL][REJETER], non_rej),
            "accuracy_decision": div(sum(cm[l][l] for l in LABELS), n),
            "taux_manuel": div(sum(cm[g][MANUEL] for g in LABELS), n)}


def decisions(dets, cfg):
    return [decision.decider(d["dets"], cfg)["decision"] for d in dets]


def calibrer(dets, gt, cfg):
    grille = []
    for cmin in [round(0.05 * k, 2) for k in range(2, 11)]:
        for chaut in [round(0.05 * k, 2) for k in range(8, 19)]:
            if chaut < cmin:
                continue
            c = copy.deepcopy(cfg)
            c["decision"].update(conf_min=cmin, conf_haute=chaut)
            m = metriques(gt, decisions(dets, c))
            grille.append({"conf_min": cmin, "conf_haute": chaut, **{k: v for k, v in m.items() if k != "matrice"}})
    ok = [g for g in grille if g["fuite_critique"] <= 0.05]       # objectif : rappel >= 95 %
    if ok:   # parmi les réglages sûrs : meilleure exactitude, puis moins de manuel, puis moins de sur-rejet
        best = max(ok, key=lambda g: (g["accuracy_decision"], -g["taux_manuel"], -(g["sur_rejet"] or 0)))
    else:
        best = min(grille, key=lambda g: g["fuite_critique"])
    return best, grille, bool(ok)


def fmt(x):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--donnees", default=None)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--detector", default="yolo", choices=["yolo", "mock"])
    ap.add_argument("--modele", default=None)
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--sains", default=None, help="dossier d'images sans défaut (mesure les faux rejets)")
    ap.add_argument("--calibrer", action="store_true")
    ap.add_argument("--appliquer", action="store_true", help="écrit les seuils calibrés dans configs/seuils.yaml")
    ap.add_argument("--eclairage", action="store_true")
    ap.add_argument("--refaire", action="store_true", help="ignore le cache des détections")
    a = ap.parse_args(argv)

    if a.split == "test" and (a.calibrer or a.appliquer):
        sys.exit("Interdit : on ne règle JAMAIS les seuils sur le jeu de test. Calibrez sur --split val.")
    if a.split == "test":
        print("ATTENTION : jeu de test, à n'évaluer qu'UNE SEULE FOIS, avec des seuils déjà figés.")

    cfg = decision.charger_config(a.config)
    donnees = decision.resoudre(a.donnees or cfg["chemins"]["donnees"])
    noms = acquisition.charger_noms(donnees)
    det = inference.creer_detecteur(a.detector, cfg, noms, a.modele, a.imgsz)
    items = lister(donnees, a.split, noms, decision.resoudre(a.sains) if a.sains else None)
    gt = [decision.decision_verite(it["classes"], cfg) for it in items]
    tag = "mock" if a.detector == "mock" else f"yolo{int(os.path.getmtime(decision.resoudre(a.modele or cfg['chemins']['modele'])))}_{a.imgsz or cfg['ligne']['imgsz']}"
    res_dir = decision.resoudre("results")
    res_dir.mkdir(exist_ok=True)
    out = {"split": a.split, "detecteur": det.nom, "n_images": len(items), "seuils": cfg["decision"]}

    print(f"Images : {len(items)} | détecteur : {det.nom}")
    dets = detections(items, det, None, f"{tag}_{a.split}_original", a.refaire)

    if a.calibrer:
        best, grille, atteint = calibrer(dets, gt, cfg)
        json.dump(grille, open(res_dir / f"calibration_{a.split}.json", "w"), indent=1)
        print(("Objectif fuite critique <= 5 % atteint. " if atteint else "OBJECTIF NON ATTEINT : réglage le moins risqué. ")
              + f"Seuils retenus : conf_min={best['conf_min']}, conf_haute={best['conf_haute']} "
              f"(fuite {fmt(best['fuite_critique'])}, accuracy {fmt(best['accuracy_decision'])}, manuel {fmt(best['taux_manuel'])})")
        cfg["decision"].update(conf_min=best["conf_min"], conf_haute=best["conf_haute"])
        out["calibration"] = {"retenus": best, "objectif_atteint": atteint}
        if a.appliquer:
            yaml.safe_dump({"conf_min": best["conf_min"], "conf_haute": best["conf_haute"]},
                           open(decision.resoudre("configs/seuils.yaml"), "w"))
            print("Seuils écrits dans configs/seuils.yaml (à commiter).")

    m = metriques(gt, decisions(dets, cfg))
    out["decision"] = m
    print("\nMatrice de décision (lignes = attendue, colonnes = prise) :")
    print(f"{'':10s}" + "".join(f"{l:>10s}" for l in LABELS))
    for g in LABELS:
        print(f"{g:10s}" + "".join(f"{m['matrice'][g][p]:10d}" for p in LABELS))
    print(f"Fuite critique (à rejeter -> accepté) : {fmt(m['fuite_critique'])}  [objectif <= 0.05]")
    print(f"Rappel de rejet : {fmt(m['rappel_rejet'])} | rappel non-accepté (rejet ou manuel) : {fmt(m['rappel_non_accepte'])}")
    print(f"Sur-rejet : {fmt(m['sur_rejet'])} | accuracy décision : {fmt(m['accuracy_decision'])} | manuel : {fmt(m['taux_manuel'])}")
    if not a.sains:
        print("Note : sans images saines, les FAUX REJETS sur pièces saines ne sont pas mesurables (limite du dataset).")

    lignes = ["| Variante | Fuite critique | Rappel rejet | Sur-rejet | Accuracy décision | Manuel |", "|---|---|---|---|---|---|",
              f"| original | {fmt(m['fuite_critique'])} | {fmt(m['rappel_rejet'])} | {fmt(m['sur_rejet'])} | {fmt(m['accuracy_decision'])} | {fmt(m['taux_manuel'])} |"]
    if a.eclairage:
        out["eclairage"] = {}
        variantes = {**preprocessing.DEGRADATIONS}
        for nom, fn in variantes.items():
            for avec_clahe in (False, True):
                f2 = (lambda im, fn=fn: preprocessing.clahe(fn(im))) if avec_clahe else fn
                etiquette = nom + (" + CLAHE" if avec_clahe else "")
                d2 = detections(items, det, f2, f"{tag}_{a.split}_{nom}{'_clahe' if avec_clahe else ''}", a.refaire)
                m2 = metriques(gt, decisions(d2, cfg))
                out["eclairage"][etiquette] = {k: v for k, v in m2.items() if k != "matrice"}
                lignes.append(f"| {etiquette} | {fmt(m2['fuite_critique'])} | {fmt(m2['rappel_rejet'])} | "
                              f"{fmt(m2['sur_rejet'])} | {fmt(m2['accuracy_decision'])} | {fmt(m2['taux_manuel'])} |")
        noms_v = ["original"] + list(out["eclairage"])
        vals = [m["fuite_critique"]] + [v["fuite_critique"] for v in out["eclairage"].values()]
        plt.figure(figsize=(9, 4))
        plt.bar(noms_v, vals)
        plt.axhline(0.05, color="red", ls="--", label="objectif 5 %")
        plt.xticks(rotation=60, ha="right")
        plt.ylabel("Fuite critique")
        plt.legend()
        plt.tight_layout()
        plt.savefig(res_dir / f"robustesse_{a.split}.png", dpi=120)
        print("\n" + "\n".join(lignes))

    fig, ax = plt.subplots(figsize=(5, 4))
    mat = [[m["matrice"][g][p] for p in LABELS] for g in LABELS]
    ax.imshow(mat, cmap="Blues")
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, mat[i][j], ha="center", va="center", color="white" if mat[i][j] > max(map(max, mat)) / 2 else "black")
    ax.set_xlabel("Décision prise")
    ax.set_ylabel("Décision attendue")
    ax.set_title(f"Décision de l'agent ({a.split})")
    plt.tight_layout()
    plt.savefig(res_dir / f"decision_{a.split}_confusion.png", dpi=120)

    json.dump(out, open(res_dir / f"evaluation_{a.split}.json", "w", encoding="utf-8"), indent=2, default=str)
    (res_dir / f"evaluation_{a.split}.md").write_text("\n".join(lignes), encoding="utf-8")
    print(f"\nRésultats : results/evaluation_{a.split}.json, .md, decision_{a.split}_confusion.png")
    return out


if __name__ == "__main__":
    main()
