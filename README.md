# Projet Deep Learning : MLP, CNN et RNN/LSTM avec PyTorch

Ce projet présente l’entraînement et l’évaluation de trois architectures de deep learning : MLP, CNN et RNN/LSTM.

L’objectif est de comparer plusieurs familles de réseaux de neurones sur des types de données différents :

* MLP pour les données tabulaires
* CNN pour les images
* RNN/LSTM pour les données séquentielles

Le projet est réalisé avec Python, PyTorch, Scikit-learn, Pandas et Matplotlib.

## 1. Objectifs du projet

Les objectifs principaux sont :

* préparer les données ;
* entraîner plusieurs modèles de deep learning ;
* évaluer les modèles avec des métriques adaptées ;
* générer des visualisations ;
* comparer les performances des architectures MLP, CNN et RNN/LSTM.

## 2. Datasets utilisés

### 2.1 Breast Cancer Wisconsin Dataset

Ce dataset est utilisé pour le modèle MLP.

Il contient :

* 569 observations ;
* 30 variables numériques ;
* une variable cible `target`.

La variable cible représente :

* `0` : tumeur maligne ;
* `1` : tumeur bénigne.

### 2.2 Digits Dataset

Ce dataset est utilisé pour les modèles CNN et RNN/LSTM.

Il contient des images de chiffres manuscrits de taille 8 × 8 pixels.

Les classes sont les chiffres de 0 à 9.

## 3. Modèles utilisés

### 3.1 MLP

Le modèle MLP est utilisé pour la classification du cancer du sein à partir de données tabulaires.

Fichier principal :

```bash
main_mlp.py
```

Résultats :

```text
results/mlp
```

### 3.2 CNN

Le modèle CNN est utilisé pour la classification d’images de chiffres manuscrits.

Fichier principal :

```bash
main_cnn.py
```

Résultats :

```text
results/cnn
```

### 3.3 RNN/LSTM

Le modèle RNN/LSTM est utilisé sur le dataset Digits en considérant chaque image 8 × 8 comme une séquence de 8 lignes.

Fichier principal :

```bash
main_rnn.py
```

Résultats :

```text
results/rnn
```

## 4. Comparaison des modèles

Le fichier suivant permet de comparer les performances des trois modèles :

```bash
compare_models.py
```

Il génère :

```text
results/comparaison_modeles.csv
results/comparaison_modeles.txt
results/comparaison_accuracy.png
```

## 5. Structure du projet

```text
PROJET_DEEPLEARNING
├── data
│   ├── breast_cancer.csv
│   └── digits.csv
├── notebooks
│   └── projet_mlp_breast_cancer.ipynb
├── results
│   ├── mlp
│   │   ├── courbe_accuracy.png
│   │   ├── courbe_loss.png
│   │   ├── matrice_confusion.png
│   │   ├── metrics.txt
│   │   └── mlp_breast_cancer_model.pth
│   ├── cnn
│   │   ├── cnn_courbe_accuracy.png
│   │   ├── cnn_courbe_loss.png
│   │   ├── cnn_matrice_confusion.png
│   │   ├── metrics_cnn.txt
│   │   └── cnn_digits_model.pth
│   ├── rnn
│   │   ├── rnn_courbe_accuracy.png
│   │   ├── rnn_courbe_loss.png
│   │   ├── rnn_matrice_confusion.png
│   │   ├── metrics_rnn.txt
│   │   └── rnn_digits_model.pth
│   ├── comparaison_accuracy.png
│   ├── comparaison_modeles.csv
│   └── comparaison_modeles.txt
├── src
│   └── __init__.py
├── compare_models.py
├── main_mlp.py
├── main_cnn.py
├── main_rnn.py
├── README.md
├── requirements.txt
├── .gitignore
└── project_structure.txt
```

## 6. Installation

Installer les bibliothèques nécessaires avec :

```bash
pip install -r requirements.txt
```

Le fichier `requirements.txt` contient :

```text
numpy
pandas
matplotlib
scikit-learn
torch
torchvision
torchaudio
notebook
ipykernel
```

## 7. Exécution du projet

Exécuter les modèles dans cet ordre :

```bash
python main_mlp.py
python main_cnn.py
python main_rnn.py
python compare_models.py
```

Les résultats seront générés automatiquement dans le dossier `results`.

## 8. Résultats

Chaque modèle génère :

* une courbe de loss ;
* une courbe d’accuracy ;
* une matrice de confusion ;
* un fichier de métriques ;
* un modèle sauvegardé au format `.pth`.

Le fichier `compare_models.py` génère une comparaison finale des accuracies des trois architectures.

## 9. Conclusion

Ce projet montre l’utilisation de trois architectures fondamentales du deep learning :

* le MLP pour des données tabulaires ;
* le CNN pour des images ;
* le RNN/LSTM pour des données interprétées comme séquences.

Les résultats obtenus permettent de comparer les modèles selon le type de données utilisé et de mieux comprendre l’adéquation entre architecture et nature des données.
