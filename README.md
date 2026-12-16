# Prédiction du cancer du sein

Mini-projet d'Introduction à l'Intelligence Artificielle, 3e année Licence Informatique Décisionnelle en Santé Digitale.

**Réalisé par :** Hasna Tghos et Meriem Boukrab

> Outil pédagogique : il ne remplace pas un avis médical.

## Données

Jeu « Breast Cancer Wisconsin (Diagnostic) » de l'UCI, fourni par scikit-learn : 569 lignes, 30 variables numériques.
Cible `diagnosis` : 1 = maligne (212), 0 = bénigne (357).

## Contenu

| Fichier | Rôle |
|---|---|
| `modele.py` | Parties 1 et 2 : exploration, prétraitement, comparaison des modèles |
| `app.py` | Partie 3 : application Streamlit |
| `breast_cancer.csv` | Jeu de données |
| `modele.joblib` | Modèle retenu, prétraitement compris |
| `comparaison.csv` | Tableau comparatif |
| `fig_*.png` | Graphiques |
| `requirements.txt` | Bibliothèques nécessaires |

## Installation

```
python -m pip install -r requirements.txt
```

## Lancement

```
python modele.py
python -m streamlit run app.py
```

Dans l'application : charger `breast_cancer.csv`, cliquer sur **Entraîner**, remplir le formulaire, puis cliquer sur **Prédire**.

## Modèle retenu

Régression logistique sur 10 variables. Sur le jeu de test (114 patientes) : rappel 0,952, spécificité 0,986, F1 0,964, AUC 0,997.
