# projet-ML-sentiment
Analyse de sentiments avis clients Amazon — Random Forest vs Arbre de Décision
# Analyse de Sentiments — Avis Clients Amazon
**Mini Projet Machine Learning | 1ère MR-BC | AU 2025/2026**  
**Responsable : Dr. Fadoua BOUAFIF**

---

## Problématique
Classification automatique des avis clients e-commerce (positif/négatif)
avec génération de recommandations pour l'entreprise.

## Méthodes utilisées
- Arbre de Décision — Accuracy : 71.24%
- **Random Forest — Accuracy : 79.00%** ← Meilleur modèle

## Dataset
Amazon Customer Reviews (3.6M avis)  
Téléchargeable sur : https://www.kaggle.com/datasets/kritanjalijain/amazon-reviews

## Fichiers
| Fichier | Description |
|---------|-------------|
| `rapport_sentiment.html` | Rapport complet (ouvrir dans navigateur) |
| `sentiment_rf_dt.py` | Code Python complet |
| `dashboard_amazon.png` | Graphiques et résultats |

## Lancer le code
```bash
pip install scikit-learn pandas numpy matplotlib seaborn
python sentiment_rf_dt.py
```
