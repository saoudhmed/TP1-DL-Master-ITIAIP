"""Fonctions du TP1 : Le Perceptron de Frank Rosenblatt (1958).

Extraites du notebook `notebooks/TP1_Perceptron_Rosenblatt.ipynb`.
Convention : les données augmentées X_b ont une première colonne x_0 = 1 (biais w_0 = b).
"""
import copy

import numpy as np


def add_bias(X):
    """Ajoute une colonne de 1 (x_0 = 1) en première position : (m, n) -> (m, n + 1)."""
    X = np.asarray(X, dtype=float)
    return np.hstack([np.ones((X.shape[0], 1)), X])


def activation_signe(z):
    """Fonction signe bipolaire : +1 si z >= 0, sinon -1 (scalaire ou tableau)."""
    return np.where(z >= 0, 1, -1)


def predict_one_example_loop(x, w):
    """Prédiction d'un seul exemple (version boucle)."""
    z = 0.0
    for j in range(len(w)):
        z += w[j] * x[j]
    return activation_signe(z)


def predict(X_b, w):
    """Prédiction vectorisée : signe(X_b w)."""
    return activation_signe(np.dot(X_b, w))


def compute_errors_loop(X_b, y, w):
    """Nombre d'erreurs de classification (version boucle)."""
    errors = 0
    for i in range(X_b.shape[0]):
        if predict_one_example_loop(X_b[i], w) != y[i]:
            errors += 1
    return errors


def compute_metrics(X_b, y, w):
    """Retourne (nombre d'erreurs, accuracy, critère de Rosenblatt J(w))."""
    m = X_b.shape[0]
    y_hat = predict(X_b, w)
    errors = int(np.sum(y_hat != y))
    accuracy = 1 - errors / m
    cost = float(np.sum(np.maximum(0, -y * np.dot(X_b, w))))
    return errors, accuracy, cost


def train_perceptron(X_b, y, w_in, eta=0.2, max_epochs=100, verbose=True):
    """Règle d'apprentissage de Rosenblatt (mise à jour en ligne).

    Retourne les poids finaux et un historique {'errors', 'params', 'epochs'}.
    """
    m = X_b.shape[0]
    w = copy.deepcopy(w_in).astype(float)
    history = {"errors": [], "params": [], "epochs": []}

    for epoch in range(1, max_epochs + 1):
        errors = 0
        for i in range(m):
            y_hat = predict(X_b[i], w)
            if y_hat != y[i]:
                w += eta * (y[i] - y_hat) * X_b[i]
                errors += 1

        history["errors"].append(errors)
        history["params"].append(w.copy())
        history["epochs"].append(epoch)

        if verbose:
            print(f"Époque {epoch:3d} | Erreurs : {errors:2d} | w = {w}")

        if errors == 0:
            if verbose:
                print(f"--> Convergence atteinte à l'époque {epoch} !")
            break

    return w, history


def zscore_normalize_features(X):
    """Normalisation Z-score par colonne (avant l'ajout du biais). Retourne X_norm, mu, sigma."""
    mu = np.mean(X, axis=0)
    sigma = np.std(X, axis=0)
    return (X - mu) / sigma, mu, sigma


def heaviside(z):
    """Fonction échelon {0, 1} : 1 si z > 0."""
    return np.where(z > 0, 1, 0)


def predict_xor_mlp(X):
    """XOR par un réseau à une couche cachée (h1 = OU, h2 = ET, sortie = h1 ET NON h2)."""
    X_b = add_bias(X)
    W_hidden = np.array([[-0.5, 1.0, 1.0],
                         [-1.5, 1.0, 1.0]])
    H = heaviside(np.dot(X_b, W_hidden.T))
    w_out = np.array([-0.5, 1.0, -1.0])
    return heaviside(np.dot(add_bias(H), w_out))