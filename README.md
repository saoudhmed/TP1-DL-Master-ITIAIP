# TP1 – Le Perceptron de Frank Rosenblatt (1958)

Travail pratique du module **Deep Learning et Réseaux de Neurones**, Master ITIAIP (Semestre 3), ESEF Béni Mellal, Université Sultan Moulay Slimane.

- **Réalisé par :** SAOUD MOHAMED
- **Encadré par :** Pr. Lhoussaine DAOUDI
- **Année universitaire :** 2026-2027

## Présentation

Ce dépôt contient l'implémentation en Python du perceptron de Rosenblatt (classification binaire), d'abord avec des boucles puis de façon vectorisée avec NumPy, ainsi que l'étude de sa règle d'apprentissage, de l'effet du taux d'apprentissage, de l'initialisation et de la normalisation, et de ses limites (problème XOR).

## Documents

- [Compte rendu complet (PDF)](report/Compte_Rendu_TP1.pdf)
- [Notebook du TP](notebooks/TP1_Perceptron_Rosenblatt.ipynb)
  
## Objectifs

- Implémenter le perceptron : biais `x0 = 1`, potentiel `z = w·x`, activation signe.
- Passer d'une version à boucles à une version vectorisée (`signe(X_b w)`).
- Mesurer erreurs, accuracy et critère de Rosenblatt `J(w)`.
- Étudier la convergence de la règle d'apprentissage et l'influence de `η`, de l'initialisation et de la normalisation Z-score.
- Mettre en évidence la limite du perceptron (XOR) et la dépasser par *feature engineering* et par un réseau à une couche cachée.
- Comparer avec `scikit-learn`.

## Contenu des exercices

| Exercice | Thème |
| :---: | :--- |
| 1 | Représentation du modèle (biais, prédiction par boucle et vectorisée) |
| 2 | Erreurs, accuracy et critère de Rosenblatt |
| 3 | Algorithme d'apprentissage de Rosenblatt |
| 4 | Taux d'apprentissage η et initialisation |
| 5 | Normalisation des caractéristiques (Z-score) |
| 6 | XOR, caractéristique `x1·x2`, réseau multicouche |
| 7 | Comparaison avec `scikit-learn` (optionnel) |

## Résultats principaux

Tous les résultats proviennent de l'exécution du notebook.

| Expérience | Résultat |
| :--- | :--- |
| Ex. 3 – données du TD1, η = 0,2, w⁽⁰⁾ = 0 | Convergence à l'époque 15, w = [−2,4 ; −1,2 ; 0 ; 1,6] |
| Ex. 4 – w⁽⁰⁾ = 0 | 2 époques pour η = 1 ; 0,1 ; 0,001 |
| Ex. 4 – w⁽⁰⁾ = (3, −5, 5) | 3, 13 puis 1166 époques pour η = 1 ; 0,1 ; 0,001 |
| Ex. 5 – données brutes | Pas de convergence en 5000 époques (28 erreurs) |
| Ex. 5 – données normalisées | Convergence en 4 époques |
| Ex. 6.1 – ET / OU | Convergence en 4 époques |
| Ex. 6.1 – XOR | Pas de convergence en 50 époques |
| Ex. 6.2 – avec `x1·x2` | Convergence en 8 époques |
| Ex. 6.3 – MLP | Sorties `[0 1 1 0]` |
| Ex. 7 – `scikit-learn` | Accuracy 1,000 ; cosinus entre les poids 0,9999 |

## Technologies

Python 3.14.2, NumPy, Matplotlib, scikit-learn, Jupyter (VS Code).

## Structure du dépôt

```
TP1-DL-Master-ITIAIP/
├── README.md
├── notebooks/TP1_Perceptron_Rosenblatt.ipynb
├── report/Compte_Rendu_TP1.pdf
├── screenshots/
├── src/perceptron.py
├── requirements.txt
└── LICENSE
```

`src/perceptron.py` regroupe les fonctions du notebook (`add_bias`, `predict`, `compute_metrics`, `train_perceptron`, `zscore_normalize_features`, `predict_xor_mlp`…).

## Installation et exécution (Windows, PowerShell)

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Sous macOS / Linux : `python3 -m venv .venv`, `source .venv/bin/activate`, puis la même commande `pip`.

Ouvrir ensuite `notebooks/TP1_Perceptron_Rosenblatt.ipynb` dans VS Code (extensions *Python* et *Jupyter*), choisir le noyau `.venv`, puis exécuter toutes les cellules (*Run All*).

Pour utiliser les fonctions en dehors du notebook :

```python
import sys
sys.path.append("src")
from perceptron import add_bias, train_perceptron
```

## Captures d'écran

Les captures de l'exécution (environnement, sorties et graphiques de chaque exercice) sont dans le dossier `screenshots/` classées par exercice et commentées dans le compte rendu.
![Page du dépôt GitHub](screenshots/github_repo.png)

## Compétences mobilisées

Programmation scientifique avec NumPy (vectorisation), visualisation avec Matplotlib, analyse expérimentale de la convergence d'un algorithme d'apprentissage, comparaison avec `scikit-learn`, mise en place d'un environnement Python reproductible, organisation d'un dépôt GitHub.

## Sources

Cours *Apprentissage Profond et Réseau de Neurones – Chap. 1 : Le Perceptron* (Pr. L. Daoudi), sujet du TP1 et guide du TP0 (installation de Python, uv et VS Code).
