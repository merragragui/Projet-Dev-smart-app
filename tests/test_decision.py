import pytest
import decision
from decision import ACCEPTER, MANUEL, REJETER


@pytest.fixture
def cfg():
    return decision.charger_config()


def det(classe, conf, aire=0.02):
    return {"classe": classe, "conf": conf, "bbox": [0.1, 0.1, 0.3, 0.3], "aire_rel": aire}


def test_aucun_defaut(cfg):
    r = decision.decider([], cfg)
    assert r["decision"] == ACCEPTER and r["gravite_max"] == "aucune"


def test_critique_sur_rejete(cfg):
    assert decision.decider([det("crazing", 0.9)], cfg)["decision"] == REJETER


def test_critique_incertain_va_en_manuel(cfg):
    assert decision.decider([det("inclusion", 0.4)], cfg)["decision"] == MANUEL


def test_detection_sous_seuil_ignoree(cfg):
    assert decision.decider([det("crazing", 0.10)], cfg)["decision"] == ACCEPTER


def test_majeur_en_manuel(cfg):
    assert decision.decider([det("pitted_surface", 0.8)], cfg)["decision"] == MANUEL


def test_mineur_petit_accepte_et_signale(cfg):
    r = decision.decider([det("scratches", 0.8, 0.02)], cfg)
    assert r["decision"] == ACCEPTER and "signalé" in r["raisons"][0]


def test_mineur_etendu_en_manuel(cfg):
    assert decision.decider([det("scratches", 0.8, 0.40)], cfg)["decision"] == MANUEL


def test_priorite_rejet(cfg):
    r = decision.decider([det("scratches", 0.9), det("pitted_surface", 0.9), det("crazing", 0.95)], cfg)
    assert r["decision"] == REJETER and r["gravite_max"] == "critique"


def test_classe_inconnue_par_prudence(cfg):
    assert decision.decider([det("rouille", 0.9)], cfg)["decision"] == MANUEL


def test_decision_verite(cfg):
    assert decision.decision_verite(["scratches", "crazing"], cfg) == REJETER
    assert decision.decision_verite(["pitted_surface"], cfg) == MANUEL
    assert decision.decision_verite(["patches"], cfg) == ACCEPTER
    assert decision.decision_verite([], cfg) == ACCEPTER
