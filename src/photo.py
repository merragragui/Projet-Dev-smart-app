"""Analyse d'une photo isolée (dashboard) : détection + décision. N'écrit rien dans la base."""
import cv2

import decision


def dessiner(img, defauts):
    """Retourne une copie de l'image avec les boîtes, classes et confiances des défauts retenus."""
    out = img.copy()
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    h, w = out.shape[:2]
    for d in defauts:
        x1, y1, x2, y2 = d["bbox"]
        p1 = (int(x1 * w), int(y1 * h))
        cv2.rectangle(out, p1, (int(x2 * w), int(y2 * h)), (0, 0, 255), 2)
        cv2.putText(out, f"{d['classe']} {d['conf']:.2f}", (p1[0], max(12, p1[1] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    return out


def analyser_image(img, detecteur, cfg):
    """Retourne (résultat de décision, durée d'inférence en ms, image annotée).
    Image illisible ou erreur du modèle -> CONTRÔLE MANUEL, comme sur la ligne."""
    if img is None:
        return ({"decision": decision.MANUEL, "gravite_max": "inconnue",
                 "raisons": ["image illisible"], "defauts": []}, 0.0, None)
    if detecteur is None:
        return ({"decision": decision.MANUEL, "gravite_max": "inconnue",
                 "raisons": ["modèle indisponible"], "defauts": []}, 0.0, dessiner(img, []))
    try:
        dets, ms = detecteur.predire(img, None)
        res = decision.decider(dets, cfg)
    except Exception as e:  # noqa: BLE001
        res = {"decision": decision.MANUEL, "gravite_max": "inconnue",
               "raisons": [f"erreur_modele: {e}"], "defauts": []}
        ms = 0.0
    return res, ms, dessiner(img, res["defauts"])