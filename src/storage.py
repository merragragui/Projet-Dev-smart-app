"""Stockage SQLite : une ligne par pièce, alertes de dérive, statut des lots."""
import json
import sqlite3
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS pieces (
  idx INTEGER PRIMARY KEY, piece_id TEXT UNIQUE, horodatage TEXT, lot TEXT, image TEXT,
  classe_vraie TEXT, decision TEXT, gravite_max TEXT, n_defauts INTEGER, defauts_json TEXT,
  raisons TEXT, conf_max REAL, ms_inference REAL, ms_total REAL, erreur TEXT);
CREATE TABLE IF NOT EXISTS alertes (
  id INTEGER PRIMARY KEY AUTOINCREMENT, horodatage TEXT, idx INTEGER, type_defaut TEXT,
  p_ref REAL, p_courant REAL, seuil REAL, message TEXT);
CREATE TABLE IF NOT EXISTS lots (
  lot TEXT PRIMARY KEY, n_pieces INTEGER, taux_rejet REAL, statut TEXT, decide_par TEXT, horodatage TEXT);
"""
STATUTS_FINAUX = ("REJET_CONFIRME", "LIBERE")


def connecter(db):
    Path(db).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db), timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    return conn


def inserer_piece(conn, piece, res, ms_inference, ms_total, erreur=None):
    conf_max = max((d["conf"] for d in res["defauts"]), default=0.0)
    conn.execute(
        "INSERT OR REPLACE INTO pieces VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (piece["index"], piece["piece_id"], piece["horodatage"], piece["lot"], piece["chemin"],
         piece.get("classe_vraie"), res["decision"], res["gravite_max"], len(res["defauts"]),
         json.dumps(res["defauts"], ensure_ascii=False), " | ".join(res["raisons"]),
         conf_max, ms_inference, ms_total, erreur))
    conn.commit()


def lire_pieces(conn):
    return pd.read_sql_query("SELECT * FROM pieces ORDER BY idx", conn)


def lire_alertes(conn):
    return pd.read_sql_query("SELECT * FROM alertes ORDER BY id DESC", conn)


def lire_lots(conn):
    return pd.read_sql_query("SELECT * FROM lots ORDER BY lot", conn)


def dernier_index(conn):
    r = conn.execute("SELECT MAX(idx) FROM pieces").fetchone()[0]
    return -1 if r is None else int(r)


def inserer_alerte(conn, a):
    conn.execute("INSERT INTO alertes (horodatage, idx, type_defaut, p_ref, p_courant, seuil, message) "
                 "VALUES (?,?,?,?,?,?,?)",
                 (a["horodatage"], a["idx"], a["type_defaut"], a["p_ref"], a["p_courant"], a["seuil"], a["message"]))
    conn.commit()


def derniere_alerte_idx(conn, type_defaut):
    r = conn.execute("SELECT MAX(idx) FROM alertes WHERE type_defaut=?", (type_defaut,)).fetchone()[0]
    return None if r is None else int(r)


def maj_lot(conn, lot, taille_lot, seuil_rejet, horodatage):
    """Met à jour le lot. Un lot complet dont le taux de rejet dépasse le seuil attend une validation humaine."""
    n, rej = conn.execute("SELECT COUNT(*), SUM(decision='REJETER') FROM pieces WHERE lot=?", (lot,)).fetchone()
    taux = (rej or 0) / n if n else 0.0
    ancien = conn.execute("SELECT statut FROM lots WHERE lot=?", (lot,)).fetchone()
    if ancien and ancien[0] in STATUTS_FINAUX:
        statut = ancien[0]
    elif n >= taille_lot:
        statut = "EN_ATTENTE_VALIDATION" if taux > seuil_rejet else "OK"
    else:
        statut = "EN_COURS"
    conn.execute("INSERT INTO lots (lot, n_pieces, taux_rejet, statut, decide_par, horodatage) VALUES (?,?,?,?,NULL,?) "
                 "ON CONFLICT(lot) DO UPDATE SET n_pieces=excluded.n_pieces, taux_rejet=excluded.taux_rejet, "
                 "statut=excluded.statut", (lot, n, taux, statut, horodatage))
    conn.commit()
    return statut


def valider_lot(conn, lot, statut, par, horodatage):
    if statut not in STATUTS_FINAUX:
        raise ValueError(f"statut invalide : {statut}")
    conn.execute("UPDATE lots SET statut=?, decide_par=?, horodatage=? WHERE lot=?", (statut, par, horodatage, lot))
    conn.commit()
