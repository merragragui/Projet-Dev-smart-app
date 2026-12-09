"""Statistiques qualité : taux par lot, Pareto, carte de contrôle et détection de dérive."""
import json
import math

import pandas as pd

DECISIONS = ["ACCEPTER", "MANUEL", "REJETER"]


def types_par_piece(df):
    """Série : ensemble des classes de défauts retenues pour chaque pièce."""
    def extraire(js):
        try:
            return {d["classe"] for d in json.loads(js or "[]")}
        except (ValueError, TypeError):
            return set()
    return df["defauts_json"].map(extraire)


def taux_par_lot(df):
    t = pd.crosstab(df["lot"], df["decision"]).reindex(columns=DECISIONS, fill_value=0)
    t["n"] = t.sum(axis=1)
    for d in DECISIONS:
        t[f"taux_{d.lower()}"] = t[d] / t["n"]
    return t


def pareto(df):
    cmp = {}
    for s in types_par_piece(df):
        for c in s:
            cmp[c] = cmp.get(c, 0) + 1
    p = pd.DataFrame({"pieces": pd.Series(cmp, dtype=int)}).sort_values("pieces", ascending=False)
    if len(p):
        p["cumul_%"] = 100 * p["pieces"].cumsum() / p["pieces"].sum()
    return p


def detecter_derive(types, noms_classes, ref_n=200, fenetre=100, z=3.0, delta_min=0.05, causes=None):
    """Compare la proportion de pièces contenant chaque type de défaut sur la fenêtre courante
    à celle de la référence (début du flux). Alerte si p_courant > p_ref + z·σ et hausse >= delta_min."""
    causes = causes or {}
    if len(types) < ref_n + fenetre:
        return []
    ref, cur = types.iloc[:ref_n], types.iloc[-fenetre:]
    alertes = []
    for c in noms_classes:
        k0, k1 = sum(c in s for s in ref), sum(c in s for s in cur)
        p0, p1 = (k0 + 1) / (ref_n + 2), k1 / fenetre          # lissage de Laplace pour p0
        seuil = p0 + z * math.sqrt(p0 * (1 - p0) / fenetre)
        if p1 > seuil and (p1 - p0) >= delta_min:
            piste = f" Piste : {causes[c]}." if c in causes else ""
            alertes.append({"type_defaut": c, "p_ref": p0, "p_courant": p1, "seuil": seuil,
                            "message": f"« {c} » passe de {p0:.0%} à {p1:.0%} sur les {fenetre} dernières pièces "
                                       f"(limite {seuil:.0%}).{piste} À vérifier par le service maintenance."})
    return alertes


def carte_controle(types, classe, taille_bloc=50, ref_n=200, z=3.0):
    """Carte p : proportion de pièces avec ce défaut par bloc, limites de contrôle issues de la référence."""
    pres = types.map(lambda s: classe in s).astype(float).reset_index(drop=True)
    ref = pres.iloc[:ref_n] if len(pres) >= ref_n else pres
    pbar = float(ref.mean()) if len(ref) else 0.0
    sig = math.sqrt(max(pbar * (1 - pbar), 1e-9) / taille_bloc)
    blocs = [pres.iloc[i:i + taille_bloc] for i in range(0, len(pres) - taille_bloc + 1, taille_bloc)]
    return pd.DataFrame({"bloc": [i + 1 for i in range(len(blocs))], "p": [float(b.mean()) for b in blocs],
                         "moyenne_ref": pbar, "limite_haute": min(1.0, pbar + z * sig),
                         "limite_basse": max(0.0, pbar - z * sig)}).set_index("bloc")
