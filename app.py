"""
Market Mood — l'humeur du marché face aux news financières.
Colle un titre de news (en anglais) : l'app trouve son sentiment, son type,
puis affiche ce qui s'est passé en Bourse dans les cas similaires.

Projet de Carla Mery — Bachelor Data Analytics & IA, EDC Paris Business School.
"""
import re

import pandas as pd
import streamlit as st

# ------------------------------------------------------------------
# 1. Réglages de la page
# ------------------------------------------------------------------
st.set_page_config(page_title="Market Mood", page_icon="📰", layout="centered")

MIN_CAS = 5  # en dessous, pas assez de précédents pour afficher un scénario

# ------------------------------------------------------------------
# 2. Les règles pour trouver le TYPE d'événement (phase 4)
#    L'ordre compte : la première règle qui marche gagne.
# ------------------------------------------------------------------
REGLES = [
    ("Rachat / fusion",            r"acquir|\bbuy\b|to buy|takeover|merger|\bdeal\b|to sell|exclusive talks"),
    ("Justice / régulation",       r"\bsues?\b|lawsuit|court|judge|jury|\bfines?\b|settle|antitrust|regulat|\bsec\b|probe|indict|bribery|restrict|subsid"),
    ("Scandale / fraude",          r"scandal|fraud"),
    ("Changement de dirigeant",    r"\bceo\b|chief executive|steps down|appoint|\bnames\b|director"),
    ("Prévisions",                 r"forecast|outlook|guidance|\bwarns?\b|targets?|\bexpects\b"),
    ("Résultats trimestriels",     r"result|quarter|earnings|profit|sales|revenue|beats|miss|subscribers|\bloss\b"),
    ("Nouveau produit",            r"unveil|launch|chatbot|new product"),
    ("Concurrence / choc externe", r"rival|competit|selloff|start-up|tariff|\bwar\b|recall"),
]


def type_regles(titre: str) -> str:
    t = titre.lower()
    for type_, motif in REGLES:
        if re.search(motif, t):
            return type_
    return "Inconnu"


# ------------------------------------------------------------------
# 3. Le SENTIMENT : FinBERT + règle "beats / misses" (phase 3)
# ------------------------------------------------------------------
TRADUCTION = {"positive": "Positif", "negative": "Négatif", "neutral": "Neutre"}


@st.cache_resource(show_spinner="Chargement de FinBERT (une seule fois)…")
def charger_finbert():
    from transformers import pipeline
    return pipeline("text-classification", model="ProsusAI/finbert")


def sentiment_hybride(titre: str, sentiment_finbert: str) -> str:
    """Si FinBERT hésite (Neutre), on cherche le jargon de Wall Street."""
    if sentiment_finbert != "Neutre":
        return sentiment_finbert
    t = titre.lower()
    if re.search(r"\bbeats?\b|\btops\b|above (estimates|expectations)", t):
        return "Positif"
    if re.search(r"\bmiss(es)?\b|below (estimates|expectations)|\bwarns?\b", t):
        return "Négatif"
    return "Neutre"


# ------------------------------------------------------------------
# 4. La CARTE DES SCÉNARIOS (phase 5) : médianes sur 66 événements
# ------------------------------------------------------------------
@st.cache_data
def charger_carte():
    return pd.read_csv("carte_scenarios.csv")


def trouver_scenario(typ: str, sent: str, carte: pd.DataFrame):
    """Renvoie (ligne du scénario, message) ; ligne = None si pas de scénario."""
    if typ == "Inconnu":
        return None, "Type d'événement non reconnu : aucun scénario affiché."
    if typ == "Rachat / fusion":
        sent = "Positif"  # un rachat fait peu bouger l'acheteur, quel que soit le ton
    elif sent == "Neutre":
        return None, "Pas de signal clair : la news est jugée neutre."
    ligne = carte[(carte["type"] == typ) & (carte["sentiment"] == sent)]
    if ligne.empty or ligne.iloc[0]["nombre"] < MIN_CAS:
        return None, f"Pas assez de précédents (moins de {MIN_CAS} cas) pour « {typ} · {sent} »."
    return ligne.iloc[0], ""


def lire_suite(j: float, j30: float) -> str:
    if j * j30 > 0 and abs(j30) > abs(j):
        return "la tendance a continué"
    if abs(j30) < abs(j) / 2:
        return "la réaction s'est largement effacée"
    return "la réaction s'est atténuée"


# ------------------------------------------------------------------
# 5. L'interface
# ------------------------------------------------------------------
COULEURS = {"Positif": "#0b6e4f", "Négatif": "#c1121f", "Neutre": "#6b7280"}

st.title("📰 Market Mood")
st.caption("Que s'est-il passé en Bourse après des news similaires ? "
           "Colle un titre de news financière **en anglais**.")

EXEMPLES = [
    "Kering quarterly sales miss estimates as Gucci slump deepens",
    "Court fines Meta $1 billion over data transfers",
    "Hermès beats estimates as demand for Birkin bags stays strong",
    "Airbus raises full-year delivery forecast",
]
if "titre" not in st.session_state:
    st.session_state.titre = ""

st.write("Exemples :")
colonnes = st.columns(2)
for i, ex in enumerate(EXEMPLES):
    if colonnes[i % 2].button(ex, key=f"ex{i}", width="stretch"):
        st.session_state.titre = ex

titre = st.text_input("Titre de la news", key="titre",
                      placeholder="Ex. : Nvidia forecasts record revenue on AI demand")

if st.button("Analyser", type="primary", disabled=not titre.strip()):
    finbert = charger_finbert()
    carte = charger_carte()

    r = finbert(titre)[0]
    sent = sentiment_hybride(titre, TRADUCTION[r["label"].lower()])
    typ = type_regles(titre)

    st.divider()
    c1, c2 = st.columns(2)
    c1.markdown(f"**Type d'événement**  \n{typ}")
    c2.markdown(f"**Sentiment**  \n<span style='color:{COULEURS[sent]};font-weight:600'>{sent}</span> "
                f"(confiance FinBERT : {r['score']:.2f})", unsafe_allow_html=True)

    ligne, message = trouver_scenario(typ, sent, carte)
    if ligne is None:
        st.info(f"🤷 {message}\n\nL'app préfère se taire plutôt que d'inventer un chiffre.")
    else:
        j, j5, j30 = ligne["Jour J"], ligne["5 jours"], ligne["30 jours"]
        st.subheader(f"Scénario « {ligne['type']} · {ligne['sentiment']} »")
        m1, m2, m3 = st.columns(3)
        m1.metric("Jour J", f"{j:+.1f} %")
        m2.metric("5 jours", f"{j5:+.1f} %")
        m3.metric("30 jours", f"{j30:+.1f} %")
        st.markdown(f"Sur **{int(ligne['nombre'])} cas similaires**, dans le cas typique (médiane), "
                    f"l'action a fait **{j:+.1f} %** par rapport à son indice le jour J, "
                    f"puis **{j30:+.1f} %** à 30 jours : **{lire_suite(j, j30)}**.")
        st.bar_chart(pd.DataFrame({"Rendement anormal (%)": [j, j5, j30]},
                                  index=["1 · Jour J", "2 · 5 jours", "3 · 30 jours"]))

    st.caption("⚠️ Historique, pas une prédiction ni un conseil d'investissement. "
               "Rendement anormal = rendement de l'action moins celui de son indice (S&P 500 ou CAC 40).")

# ------------------------------------------------------------------
# 6. Comment ça marche
# ------------------------------------------------------------------
with st.expander("Comment ça marche ?"):
    st.markdown("""
1. **Sentiment** : FinBERT, un modèle de langage spécialisé en finance, lit le titre.
   Une petite règle complète le jargon de Wall Street (*beats / misses estimates*).
   Testé sur 66 titres annotés à la main : 77 % d'accord avec l'annotation humaine.
2. **Type d'événement** : des règles par mots-clés (résultats, prévisions, procès, rachat…).
3. **Scénario** : 66 événements réels (15 entreprises US et françaises, 2017-2026)
   ont été mesurés par *event study*. On affiche la **médiane** des cas similaires,
   seulement s'il y en a au moins 5.
""")
    st.dataframe(charger_carte(), hide_index=True, width="stretch")
    st.caption("Limites : petit échantillon, événements choisis car marquants (biais de sélection), "
               "règles écrites à partir des mêmes titres (score optimiste).")
