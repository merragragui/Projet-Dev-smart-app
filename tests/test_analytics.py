import numpy as np
import pandas as pd
import analytics


def flux(rng, n, p, classe="scratches"):
    return [({classe} if rng.random() < p else set()) for _ in range(n)]


def test_pas_assez_de_pieces():
    assert analytics.detecter_derive(pd.Series(flux(np.random.default_rng(0), 250, 0.1)), ["scratches"]) == []


def test_flux_stable_sans_alerte():
    rng = np.random.default_rng(1)
    t = pd.Series(flux(rng, 500, 0.15))
    assert analytics.detecter_derive(t, ["scratches"]) == []


def test_derive_detectee():
    rng = np.random.default_rng(2)
    t = pd.Series(flux(rng, 200, 0.10) + flux(rng, 200, 0.10) + flux(rng, 100, 0.40))
    al = analytics.detecter_derive(t, ["scratches", "crazing"], causes={"scratches": "outil usé"})
    assert [a["type_defaut"] for a in al] == ["scratches"]
    assert al[0]["p_courant"] > al[0]["seuil"] and "outil usé" in al[0]["message"]


def test_taux_par_lot():
    df = pd.DataFrame({"lot": ["A", "A", "B"], "decision": ["REJETER", "ACCEPTER", "MANUEL"]})
    t = analytics.taux_par_lot(df)
    assert t.loc["A", "taux_rejeter"] == 0.5 and t.loc["B", "MANUEL"] == 1


def test_carte_controle():
    t = pd.Series([{"scratches"} if i % 5 == 0 else set() for i in range(400)])
    c = analytics.carte_controle(t, "scratches", taille_bloc=50, ref_n=200)
    assert len(c) == 8 and 0 <= c["limite_basse"].iloc[0] <= c["moyenne_ref"].iloc[0] <= c["limite_haute"].iloc[0] <= 1
