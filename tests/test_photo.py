import numpy as np
import decision
import photo
from decision import ACCEPTER, MANUEL, REJETER


class Faux:
    def __init__(self, dets=None, erreur=None):
        self.dets, self.erreur = dets or [], erreur

    def predire(self, image, chemin=None):
        if self.erreur:
            raise RuntimeError(self.erreur)
        return self.dets, 12.0


def det(classe, conf, aire=0.02):
    return {"classe": classe, "conf": conf, "bbox": [0.1, 0.1, 0.4, 0.4], "aire_rel": aire}


IMG = np.full((200, 200, 3), 128, np.uint8)


def test_photo_rejetee_et_annotee():
    res, ms, annotee = photo.analyser_image(IMG, Faux([det("crazing", 0.9)]), decision.charger_config())
    assert res["decision"] == REJETER and ms == 12.0
    assert annotee.shape == IMG.shape and (annotee != IMG).any() and (IMG == 128).all()   # l'original n'est pas modifié


def test_photo_acceptee_ou_manuelle():
    cfg = decision.charger_config()
    assert photo.analyser_image(IMG, Faux([]), cfg)[0]["decision"] == ACCEPTER
    assert photo.analyser_image(IMG, Faux([det("pitted_surface", 0.8)]), cfg)[0]["decision"] == MANUEL


def test_photo_illisible_ou_erreur_va_en_manuel():
    cfg = decision.charger_config()
    assert photo.analyser_image(None, Faux(), cfg)[0]["decision"] == MANUEL
    r = photo.analyser_image(IMG, Faux(erreur="boom"), cfg)[0]
    assert r["decision"] == MANUEL and "boom" in r["raisons"][0]
    assert photo.analyser_image(IMG, None, cfg)[0]["raisons"] == ["modèle indisponible"]


def test_photo_en_niveaux_de_gris():
    res, _, annotee = photo.analyser_image(np.zeros((100, 100), np.uint8), Faux([det("crazing", 0.9)]),
                                           decision.charger_config())
    assert res["decision"] == REJETER and annotee.ndim == 3