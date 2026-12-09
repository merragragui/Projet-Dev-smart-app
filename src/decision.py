"""Moteur de décision : détections + grille de gravité + seuils -> ACCEPTER / CONTRÔLE MANUEL / REJETER."""
from pathlib import Path

import yaml

RACINE = Path(__file__).resolve().parents[1]
ACCEPTER, MANUEL, REJETER = "ACCEPTER", "MANUEL", "REJETER"
PRIORITE = {ACCEPTER: 0, MANUEL: 1, REJETER: 2}
DOSSIERS = {ACCEPTER: "accepte", MANUEL: "manuel", REJETER: "rejete"}
LIBELLES = {ACCEPTER: "ACCEPTER", MANUEL: "CONTRÔLE MANUEL", REJETER: "REJETER"}


def resoudre(chemin):
    """Chemin relatif -> chemin absolu à partir de la racine du projet."""
    p = Path(chemin)
    return p if p.is_absolute() else RACINE / p


def charger_config(chemin="configs/config.yaml"):
    chemin = resoudre(chemin)
    cfg = yaml.safe_load(open(chemin, encoding="utf-8"))
    seuils = chemin.with_name("seuils.yaml")      # seuils calibrés, prioritaires
    if seuils.exists():
        cfg["decision"].update(yaml.safe_load(open(seuils, encoding="utf-8")) or {})
    return cfg


def decider(detections, cfg):
    """detections : liste de dicts {classe, conf, bbox, aire_rel}.
    Retourne {decision, gravite_max, raisons, defauts}."""
    d, classes = cfg["decision"], cfg["classes"]
    gardees = sorted((x for x in detections if x["conf"] >= d["conf_min"]), key=lambda x: -x["conf"])
    decision, grav_max, raisons, defauts = ACCEPTER, None, [], []
    ordre = {"mineur": 0, "majeur": 1, "critique": 2, "inconnue": 1}

    for x in gardees:
        nom, conf = x["classe"], x["conf"]
        grav = classes.get(nom, {}).get("gravite", "inconnue")
        if grav == "critique":
            if conf >= d["conf_haute"]:
                niveau, raison = REJETER, f"défaut critique {nom} (conf {conf:.2f})"
            else:
                niveau, raison = MANUEL, f"défaut critique {nom} incertain (conf {conf:.2f})"
        elif grav == "majeur":
            niveau, raison = MANUEL, f"défaut majeur {nom} (conf {conf:.2f})"
        elif grav == "mineur":
            if x.get("aire_rel", 0.0) > d["aire_mineur_manuel"]:
                niveau, raison = MANUEL, f"défaut mineur {nom} étendu ({x['aire_rel']:.0%} de l'image)"
            else:
                niveau, raison = ACCEPTER, f"défaut mineur {nom} signalé (conf {conf:.2f})"
        else:
            niveau, raison = MANUEL, f"classe inconnue {nom}"
        if PRIORITE[niveau] > PRIORITE[decision]:
            decision = niveau
        if grav_max is None or ordre[grav] > ordre[grav_max]:
            grav_max = grav
        raisons.append(raison)
        defauts.append({**x, "gravite": grav, "niveau": niveau})

    if not gardees:
        raisons = ["aucun défaut détecté"]
    return {"decision": decision, "gravite_max": grav_max or "aucune",
            "raisons": raisons, "defauts": defauts}


def decision_verite(classes_gt, cfg):
    """Décision attendue d'après les étiquettes (grille de gravité, sans critère de taille)."""
    gravs = {cfg["classes"].get(c, {}).get("gravite") for c in classes_gt}
    if "critique" in gravs:
        return REJETER
    if "majeur" in gravs:
        return MANUEL
    return ACCEPTER
