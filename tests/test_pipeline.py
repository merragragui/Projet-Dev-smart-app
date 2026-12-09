"""Test de bout en bout avec le détecteur simulé sur un mini dataset synthétique."""
import cv2
import numpy as np
import pytest
import yaml

import analytics, ligne, storage

NOMS = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]


@pytest.fixture
def donnees(tmp_path):
    rng = np.random.default_rng(0)
    root = tmp_path / "yolo"
    (root / "images" / "val").mkdir(parents=True)
    (root / "labels" / "val").mkdir(parents=True)
    for c, nom in enumerate(NOMS):
        for i in range(10):
            cv2.imwrite(str(root / "images" / "val" / f"{nom}_{i}.jpg"), rng.integers(0, 255, (200, 200), dtype=np.uint8))
            (root / "labels" / "val" / f"{nom}_{i}.txt").write_text(f"{c} 0.5 0.5 0.4 0.3")
    (root / "images" / "val" / "corrompue.jpg").write_bytes(b"pas une image")     # image illisible
    yaml.safe_dump({"names": dict(enumerate(NOMS))}, open(root / "data.yaml", "w"))
    return root


def lancer(donnees, tmp_path, *extra):
    return ligne.main(["--donnees", str(donnees), "--db", str(tmp_path / "q.db"), "--sorties", str(tmp_path / "s"),
                       "--detector", "mock", "--silencieux", *extra])


def test_chaine_complete(donnees, tmp_path):
    res = lancer(donnees, tmp_path, "--n", "60", "--reset")
    assert res["pieces"] == 60 and sum(res["decisions"].values()) == 60
    conn = storage.connecter(tmp_path / "q.db")
    df = storage.lire_pieces(conn)
    assert len(df) == 60 and df["decision"].isin(["ACCEPTER", "MANUEL", "REJETER"]).all()
    n_tri = sum(len(list((tmp_path / "s" / d).glob("*.jpg"))) for d in ("accepte", "manuel", "rejete"))
    assert n_tri <= 60 and n_tri >= 55        # l'image illisible n'est pas copiée


def test_image_illisible_va_en_manuel(donnees, tmp_path):
    lancer(donnees, tmp_path, "--n", "70", "--reset")
    df = storage.lire_pieces(storage.connecter(tmp_path / "q.db"))
    err = df[df["erreur"].notna()]
    assert len(err) >= 1 and (err["decision"] == "MANUEL").all()


def test_reprise(donnees, tmp_path):
    lancer(donnees, tmp_path, "--n", "20", "--reset")
    lancer(donnees, tmp_path, "--n", "15", "--reprendre")
    assert len(storage.lire_pieces(storage.connecter(tmp_path / "q.db"))) == 35


def test_refuse_d_ecraser_sans_reset(donnees, tmp_path):
    lancer(donnees, tmp_path, "--n", "5", "--reset")
    with pytest.raises(SystemExit):
        lancer(donnees, tmp_path, "--n", "5")


def test_derive_simulee_declenche_alerte(donnees, tmp_path):
    lancer(donnees, tmp_path, "--n", "420", "--reset", "--scenario", "derive:scratches:250:0.6")
    al = storage.lire_alertes(storage.connecter(tmp_path / "q.db"))
    assert "scratches" in set(al["type_defaut"])
