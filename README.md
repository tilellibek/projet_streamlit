# Application Streamlit - Loan Approval

## Fichiers attendus dans le même dossier
- `app.py`
- `loan_data.csv`
- `logistic_regression.pkl`
- `random_forest.pkl`
- `scaler.pkl`
- `metadata.json`
- `.streamlit/config.toml`

## Installation
```bash
pip install -r requirements.txt
```

## Lancement
```bash
streamlit run app.py
```

## Contenu de l'application
- **Exploration des données** : métriques + graphiques Plotly
- **Prédiction** : formulaire utilisateur + score d'approbation
- **Performance du modèle** : accuracy, precision, recall, F1, AUC, confusion matrix, ROC, importance globale

## Remarque
La régression logistique utilise le scaler. La random forest est utilisée directement sur les features préparées.
