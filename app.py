"""Partie 3 - Application Streamlit. Lancer : streamlit run app.py"""
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

# Mêmes algorithmes et grilles que dans modele.py
MODELES = {
    "Régression logistique": (LogisticRegression(max_iter=5000),
                              {"modele__C": [0.01, 0.1, 1, 10, 100]}),
    "SVM": (SVC(probability=True, random_state=42),
            {"modele__C": [0.1, 1, 10, 100], "modele__gamma": ["scale", 0.01, 0.1]}),
    "Forêt aléatoire": (RandomForestClassifier(random_state=42),
                        {"modele__n_estimators": [100, 300], "modele__max_depth": [3, 5, None]}),
}

st.set_page_config(page_title="Prédiction en santé", page_icon="🩺")
st.title("Prédiction du cancer du sein")
st.warning("Outil pédagogique : il ne remplace pas un avis médical.")

# ----- 1. Chargement -----
st.header("1. Charger un jeu de données")
fichier = st.file_uploader("Fichier CSV", type="csv")
if fichier is None:
    st.info("Chargez breast_cancer.csv pour commencer.")
    st.stop()
try:
    df = pd.read_csv(fichier)
except Exception as e:
    st.error(f"Fichier illisible : {e}")
    st.stop()
if df.empty or df.shape[1] < 2:
    st.error("Le fichier doit contenir des lignes et au moins deux colonnes.")
    st.stop()

st.write(f"{df.shape[0]} lignes, {df.shape[1]} colonnes")
st.dataframe(df.head())
st.write("Valeurs manquantes par colonne")
st.dataframe(df.isna().sum().rename("manquantes"))

# ----- 2. Entraînement -----
st.header("2. Entraîner ou recharger le modèle")
defaut = list(df.columns).index("diagnosis") if "diagnosis" in df.columns else df.shape[1] - 1
cible = st.selectbox("Cible", df.columns, index=defaut)
classes = sorted(df[cible].dropna().unique().tolist())
if len(classes) != 2:
    st.error("La cible doit avoir exactement deux classes.")
    st.stop()
positive = st.selectbox("Classe positive (maladie)", classes, index=1)
algo = st.selectbox("Algorithme", list(MODELES))
col_a, col_b = st.columns(2)
entrainer = col_a.button("Entraîner")
recharger = col_b.button("Recharger le modèle sauvegardé")

# Si le fichier ou un choix change, on oublie l'ancien modèle
contexte = (fichier.file_id, cible, positive, algo)
if st.session_state.get("contexte") != contexte:
    st.session_state.clear()
    st.session_state["contexte"] = contexte

if entrainer or recharger:
    try:
        data = df.dropna(subset=[cible])
        y = (data[cible] == positive).astype(int)
        if recharger:
            sauve = joblib.load("modele.joblib")
            modele, variables, nom = sauve["pipeline"], sauve["variables"], sauve["algorithme"]
            absentes = [v for v in variables if v not in data.columns]
            if absentes or cible in variables or positive != 1:
                raise ValueError("le modèle sauvegardé attend breast_cancer.csv, "
                                 "la cible diagnosis et la classe positive 1.")
        else:
            nom = algo
            variables = [c for c in data.columns if c != cible]
            # Formulaire réduit : les 10 variables de la partie 2, si elles existent
            try:
                selection = joblib.load("modele.joblib")["variables"]
                if set(selection) <= set(variables):
                    variables = selection
            except FileNotFoundError:
                pass
        X = data[variables]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42)

        if not recharger:
            num = X.select_dtypes("number").columns.tolist()
            cat = [c for c in variables if c not in num]
            preparation = ColumnTransformer([
                ("num", Pipeline([("imputation", SimpleImputer(strategy="median")),
                                  ("normalisation", StandardScaler())]), num),
                ("cat", Pipeline([("imputation", SimpleImputer(strategy="most_frequent")),
                                  ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat),
            ])
            estimateur, grille = MODELES[algo]
            recherche = GridSearchCV(
                Pipeline([("preparation", preparation), ("modele", estimateur)]),
                grille, scoring="f1",
                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42))
            with st.spinner("Entraînement en cours..."):
                modele = recherche.fit(X_train, y_train).best_estimator_

        st.session_state.update(modele=modele, variables=variables, nom=nom,
                                X_train=X_train, X_test=X_test, y_test=y_test)
    except FileNotFoundError:
        st.error("modele.joblib introuvable : lancez d'abord python modele.py.")
    except Exception as e:
        st.error(f"Impossible de préparer le modèle : {e}")

if "modele" not in st.session_state:
    st.stop()

s = st.session_state
modele, variables, X_train = s["modele"], s["variables"], s["X_train"]
pred = modele.predict(s["X_test"])
st.success(f"Modèle prêt : {s['nom']}")

st.subheader("Évaluation sur le jeu de test")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
ConfusionMatrixDisplay.from_predictions(s["y_test"], pred, ax=ax1, colorbar=False)
RocCurveDisplay.from_estimator(modele, s["X_test"], s["y_test"], ax=ax2)  # AUC en légende
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)
rapport = classification_report(s["y_test"], pred, output_dict=True, zero_division=0)
st.dataframe(pd.DataFrame(rapport).T.round(3))

# ----- 3. Prédiction -----
st.header("3. Prédire pour un nouveau patient")
with st.form("patient"):
    valeurs = {}
    colonnes = st.columns(2)
    for i, v in enumerate(variables):
        zone = colonnes[i % 2]
        if pd.api.types.is_numeric_dtype(X_train[v]):
            valeurs[v] = zone.number_input(v, value=float(X_train[v].median()), format="%.5f")
        else:
            valeurs[v] = zone.selectbox(v, sorted(X_train[v].dropna().unique()))
    valider = st.form_submit_button("Prédire")

if valider:
    if any(x is None for x in valeurs.values()):
        st.error("Veuillez remplir tous les champs.")
    else:
        patient = pd.DataFrame([valeurs])
        classe = modele.predict(patient)[0]
        proba = modele.predict_proba(patient)[0, 1]
        couleur, texte = ("#c62828", "POSITIF") if classe == 1 else ("#2e7d32", "NÉGATIF")
        st.markdown(
            f"<div style='background:{couleur};color:white;padding:24px;border-radius:12px;"
            f"text-align:center;font-size:32px;font-weight:bold'>{texte}</div>",
            unsafe_allow_html=True)
        st.metric("Probabilité estimée de la classe positive", f"{proba:.1%}")
