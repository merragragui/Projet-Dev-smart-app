"""Tableau de bord Streamlit : streamlit run dashboard/app.py"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import analytics, decision, inference, photo, storage  # noqa: E402

st.set_page_config(page_title="Contrôle qualité visuel", layout="wide")
cfg = decision.charger_config()
st.title("Agent de contrôle qualité visuel : acier laminé")
st.caption("Flux simulé à partir du dataset NEU-DET. Groupe 5IADO G2, projet 22.")

with st.sidebar:
    db = decision.resoudre(st.text_input("Base de données", cfg["chemins"]["db"]))
    auto = st.checkbox("Actualisation automatique", value=False)
    intervalle = st.slider("Intervalle (s)", 1, 10, 2)
    st.markdown(f"**Seuils** : conf_min = {cfg['decision']['conf_min']}, conf_haute = {cfg['decision']['conf_haute']}")

@st.cache_resource(show_spinner="Chargement du modèle...")
def charger_detecteur(modele, imgsz, date_modele):   # date_modele : recharge si best.pt change
    return inference.creer_detecteur("yolo", cfg, list(cfg["classes"]), modele, imgsz)


with st.expander("Analyser une photo", expanded=True):
    st.caption("Déposez la photo d'une pièce : le système détecte les défauts et indique s'il faut "
               "l'accepter, la rejeter ou l'envoyer en contrôle manuel. Cette analyse n'est pas enregistrée dans la base.")
    fichier = st.file_uploader("Photo de la pièce", type=["jpg", "jpeg", "png", "bmp"], key="photo_piece")
    if fichier is not None:
        octets = fichier.getvalue()
        cle = (hash(octets), cfg["decision"]["conf_min"], cfg["decision"]["conf_haute"])
        if st.session_state.get("photo_cle") != cle:           # évite de relancer le modèle à chaque actualisation
            img = cv2.imdecode(np.frombuffer(octets, np.uint8), cv2.IMREAD_COLOR)
            modele = decision.resoudre(cfg["chemins"]["modele"])
            if img is not None and not modele.exists():
                st.session_state.pop("photo_cle", None)
                st.error(f"Modèle introuvable : {modele}. Placez best.pt dans le dossier models/.")
            else:
                detecteur = None
                with st.spinner("Analyse en cours..."):
                    if img is not None:
                        try:
                            detecteur = charger_detecteur(str(modele), cfg["ligne"]["imgsz"], modele.stat().st_mtime)
                        except Exception as e:  # noqa: BLE001
                            st.error(f"Chargement du modèle impossible : {e}")
                    st.session_state["photo_res"] = photo.analyser_image(img, detecteur, cfg)
                st.session_state["photo_cle"] = cle
        if st.session_state.get("photo_cle") == cle:
            res, ms, annotee = st.session_state["photo_res"]
            libelle = decision.LIBELLES[res["decision"]]
            if res["decision"] == decision.REJETER:
                st.error(f"Décision : {libelle}")
            elif res["decision"] == decision.MANUEL:
                st.warning(f"Décision : {libelle}")
            else:
                st.success(f"Décision : {libelle}")
            gauche, droite = st.columns(2)
            if annotee is not None:
                gauche.image(annotee[..., ::-1], caption="Photo analysée (défauts encadrés)")
            droite.markdown("**Raisons**")
            for r in res["raisons"]:
                droite.markdown(f"- {r}")
            if res["defauts"]:
                droite.dataframe(pd.DataFrame([{"classe": d["classe"], "gravité": d["gravite"],
                                                "confiance": round(d["conf"], 2),
                                                "surface (% image)": round(100 * d["aire_rel"], 1)}
                                               for d in res["defauts"]]), hide_index=True)
            droite.caption(f"Inférence : {ms:.0f} ms | seuils : conf_min = {cfg['decision']['conf_min']}, "
                           f"conf_haute = {cfg['decision']['conf_haute']}")

if not db.exists():
    st.warning("Aucune base trouvée. Lancez d'abord : `python src/ligne.py --n 300 --reset`")
    st.stop()

conn = storage.connecter(db)
df, alertes, lots = storage.lire_pieces(conn), storage.lire_alertes(conn), storage.lire_lots(conn)
if df.empty:
    st.info("La base est vide : lancez la ligne simulée.")
    st.stop()

n = len(df)
part = lambda d: (df["decision"] == d).mean()                    # noqa: E731
c = st.columns(6)
c[0].metric("Pièces traitées", n)
c[1].metric("Acceptées", f"{part('ACCEPTER'):.0%}")
c[2].metric("Contrôle manuel", f"{part('MANUEL'):.0%}")
c[3].metric("Rejetées", f"{part('REJETER'):.0%}")
c[4].metric("Latence moyenne", f"{df['ms_total'].mean():.0f} ms")
c[5].metric("Latence p95", f"{df['ms_total'].quantile(0.95):.0f} ms")
if len(alertes):
    st.error(f"{len(alertes)} alerte(s) de dérive : voir l'onglet Alertes.")

t1, t2, t3, t4, t5 = st.tabs(["Vue d'ensemble", "Défauts", "Alertes", "Validation des lots", "Dernières pièces"])

with t1:
    taux = analytics.taux_par_lot(df)
    st.subheader("Décisions par lot")
    st.bar_chart(taux[analytics.DECISIONS])
    st.subheader("Taux de rejet glissant (50 pièces)")
    st.line_chart((df.set_index("idx")["decision"] == "REJETER").astype(float).rolling(50, min_periods=1).mean())
    st.dataframe(taux)

types = analytics.types_par_piece(df)
with t2:
    st.subheader("Pareto des défauts (pièces concernées)")
    p = analytics.pareto(df)
    if len(p):
        st.bar_chart(p["pieces"])
        st.dataframe(p)
    st.subheader("Carte de contrôle d'un type de défaut")
    choix = st.selectbox("Type de défaut", list(cfg["classes"]))
    carte = analytics.carte_controle(types, choix, cfg["ligne"]["taille_lot"], cfg["alertes"]["ref_n"], cfg["alertes"]["z"])
    if len(carte):
        st.line_chart(carte)
    else:
        st.caption("Pas assez de pièces pour une carte de contrôle.")

with t3:
    if alertes.empty:
        st.success("Aucune dérive détectée.")
    else:
        st.dataframe(alertes[["horodatage", "idx", "type_defaut", "p_ref", "p_courant", "seuil", "message"]])

with t4:
    st.caption("Le rejet définitif d'un lot dont le taux de rejet dépasse le seuil exige une validation humaine.")
    st.dataframe(lots)
    for _, lot in lots[lots["statut"] == "EN_ATTENTE_VALIDATION"].iterrows():
        with st.expander(f"{lot['lot']} : taux de rejet {lot['taux_rejet']:.0%}", expanded=True):
            col1, col2 = st.columns(2)
            if col1.button("Confirmer le rejet du lot", key=f"rej_{lot['lot']}"):
                storage.valider_lot(conn, lot["lot"], "REJET_CONFIRME", "operateur", datetime.now().isoformat(timespec="seconds"))
                st.rerun()
            if col2.button("Libérer le lot (rejet annulé)", key=f"lib_{lot['lot']}"):
                storage.valider_lot(conn, lot["lot"], "LIBERE", "operateur", datetime.now().isoformat(timespec="seconds"))
                st.rerun()

with t5:
    dernieres = df.tail(15).iloc[::-1]
    st.dataframe(dernieres[["piece_id", "lot", "decision", "gravite_max", "n_defauts", "raisons", "ms_total", "erreur"]])
    cols = st.columns(4)
    for col, (_, r) in zip(cols, dernieres.head(4).iterrows()):
        img = cv2.imread(r["image"]) if Path(r["image"]).exists() else None
        if img is None:
            continue
        h, w = img.shape[:2]
        for d in json.loads(r["defauts_json"] or "[]"):
            x1, y1, x2, y2 = d["bbox"]
            cv2.rectangle(img, (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h)), (0, 0, 255), 2)
            cv2.putText(img, f"{d['classe']} {d['conf']:.2f}", (int(x1 * w), max(12, int(y1 * h) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        col.image(img[..., ::-1], caption=f"{r['piece_id']} : {decision.LIBELLES.get(r['decision'], r['decision'])}")

if auto:
    time.sleep(intervalle)
    st.rerun()