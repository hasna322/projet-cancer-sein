"""Mini-projet IA - Cancer du sein (Wisconsin) - Parties 1 et 2
Lancer : python modele.py"""
import joblib
import matplotlib
matplotlib.use("Agg")                      # figures enregistrées en PNG
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, RocCurveDisplay)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ===== PARTIE 1 : exploration et prétraitement =====
data = load_breast_cancer(as_frame=True)
X = data.data
y = 1 - data.target          # on inverse : 1 = maligne (positif), 0 = bénigne
X.assign(diagnosis=y).to_csv("breast_cancer.csv", index=False)

print("Dimensions :", X.shape)
print("Types :", X.dtypes.value_counts().to_dict())
print("Cible :", y.value_counts().to_dict())
print("Valeurs manquantes :", X.isna().sum().sum())
print("Doublons :", X.duplicated().sum())
print("Valeurs égales à 0 :", (X == 0).sum()[lambda s: s > 0].to_dict())
q1, q3 = X.quantile(0.25), X.quantile(0.75)
hors = (X < q1 - 1.5 * (q3 - q1)) | (X > q3 + 1.5 * (q3 - q1))
print("Lignes avec au moins une valeur aberrante (règle IQR) :", hors.any(axis=1).sum())

# Séparation AVANT tout ajustement (évite la fuite de données)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# Graphiques (apprentissage seulement pour les variables)
y.map({0: "Bénigne", 1: "Maligne"}).value_counts().plot.bar(rot=0, title="Répartition de la cible")
plt.tight_layout(); plt.savefig("fig_cible.png"); plt.close()

cols = ["mean radius", "mean texture", "worst concave points", "worst area"]
fig, axes = plt.subplots(1, 4, figsize=(14, 4))
for ax, c in zip(axes, cols):
    ax.boxplot([X_train.loc[y_train == 0, c], X_train.loc[y_train == 1, c]])
    ax.set_xticks([1, 2], ["Bénigne", "Maligne"]); ax.set_title(c)
plt.tight_layout(); plt.savefig("fig_boites.png"); plt.close()

plt.figure(figsize=(11, 9))
plt.imshow(X_train.corr(), cmap="coolwarm", vmin=-1, vmax=1); plt.colorbar()
plt.xticks(range(30), X.columns, rotation=90, fontsize=7)
plt.yticks(range(30), X.columns, fontsize=7)
plt.tight_layout(); plt.savefig("fig_correlation.png"); plt.close()

# Sélection de 10 variables : les plus liées à la cible (test ANOVA),
# en écartant celles corrélées à plus de 0.90 avec une variable déjà retenue
scores = pd.Series(f_classif(X_train, y_train)[0], index=X.columns).sort_values(ascending=False)
corr = X_train.corr().abs()
selection = []
for c in scores.index:
    if all(corr.loc[c, s] <= 0.90 for s in selection):
        selection.append(c)
    if len(selection) == 10:
        break
print("\nVariables retenues :", selection)

# ===== PARTIE 2 : entraînement et comparaison =====
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def pipeline(modele):
    return Pipeline([("imputation", SimpleImputer(strategy="median")),
                     ("normalisation", StandardScaler()),
                     ("modele", modele)])

modeles = {
    "Régression logistique": (LogisticRegression(max_iter=5000),
                              {"modele__C": [0.01, 0.1, 1, 10, 100]}),
    "SVM": (SVC(probability=True, random_state=42),
            {"modele__C": [0.1, 1, 10, 100], "modele__gamma": ["scale", 0.01, 0.1]}),
    "Forêt aléatoire": (RandomForestClassifier(random_state=42),
                        {"modele__n_estimators": [100, 300], "modele__max_depth": [3, 5, None]}),
}

resultats, meilleurs = [], {}
_, ax = plt.subplots(figsize=(7, 6))
for nom, (modele, grille) in modeles.items():
    for jeu, variables in [("30", list(X.columns)), ("10", selection)]:
        g = GridSearchCV(pipeline(modele), grille, cv=cv, scoring="f1")
        g.fit(X_train[variables], y_train)          # le test ne sert pas au réglage
        best = g.best_estimator_
        pred = best.predict(X_test[variables])
        proba = best.predict_proba(X_test[variables])[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        resultats.append({
            "Modèle": nom, "Variables": jeu,
            "F1 CV": g.best_score_,
            "Rappel CV": cross_val_score(best, X_train[variables], y_train, cv=cv, scoring="recall").mean(),
            "Exactitude": accuracy_score(y_test, pred),
            "Précision": precision_score(y_test, pred),
            "Rappel": recall_score(y_test, pred),
            "Spécificité": tn / (tn + fp),
            "F1": f1_score(y_test, pred),
            "AUC": roc_auc_score(y_test, proba),
            "VN": tn, "FP": fp, "FN": fn, "VP": tp})
        print(nom, jeu, "variables :", g.best_params_)
        if jeu == "10":
            meilleurs[nom] = best
            RocCurveDisplay.from_predictions(y_test, proba, name=nom, ax=ax)
plt.title("Courbes ROC (10 variables)"); plt.savefig("fig_roc.png"); plt.close()

tableau = pd.DataFrame(resultats).round(3)
tableau.to_csv("comparaison.csv", index=False)
print("\n", tableau.to_string(index=False))

# Choix sur la validation croisée (pas sur le test) : rappel, puis F1
choix = (tableau[tableau.Variables == "10"]
         .sort_values(["Rappel CV", "F1 CV"], ascending=False).iloc[0]["Modèle"])
print("\nModèle retenu :", choix)
joblib.dump({"pipeline": meilleurs[choix], "variables": selection, "algorithme": choix},
            "modele.joblib")
