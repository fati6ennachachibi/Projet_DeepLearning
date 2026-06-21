import os
import re
import pandas as pd
import matplotlib.pyplot as plt


# ==============================
# 1. Configuration
# ==============================

os.makedirs("results", exist_ok=True)

models_metrics = {
    "MLP": [
        "results/mlp/metrics.txt",
        "results/metrics.txt"
    ],
    "CNN": [
        "results/cnn/metrics_cnn.txt"
    ],
    "RNN/LSTM": [
        "results/rnn/metrics_rnn.txt"
    ]
}


# ==============================
# 2. Fonction pour trouver le bon fichier
# ==============================

def find_existing_file(paths):
    for path in paths:
        if os.path.exists(path):
            return path
    return None


# ==============================
# 3. Fonction pour extraire l'accuracy
# ==============================

def extract_accuracy(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    match = re.search(r"Accuracy sur test\s*:\s*([0-9.]+)", content)

    if match:
        return float(match.group(1))

    return None


# ==============================
# 4. Lecture des métriques
# ==============================

results = []

for model_name, possible_paths in models_metrics.items():
    file_path = find_existing_file(possible_paths)

    if file_path is None:
        print(f"Fichier de métriques manquant pour : {model_name}")
        continue

    accuracy = extract_accuracy(file_path)

    if accuracy is None:
        print(f"Accuracy introuvable dans : {file_path}")
        continue

    results.append({
        "Modèle": model_name,
        "Dataset": "Breast Cancer" if model_name == "MLP" else "Digits",
        "Type de données": "Tabulaire" if model_name == "MLP" else ("Images 2D" if model_name == "CNN" else "Séquences"),
        "Accuracy": accuracy
    })


df_results = pd.DataFrame(results)

print("\nComparaison des modèles :")
print(df_results)


# ==============================
# 5. Sauvegarde en CSV
# ==============================

df_results.to_csv("results/comparaison_modeles.csv", index=False)


# ==============================
# 6. Sauvegarde en TXT
# ==============================

with open("results/comparaison_modeles.txt", "w", encoding="utf-8") as f:
    f.write("Comparaison finale des modèles MLP, CNN et RNN/LSTM\n")
    f.write("===================================================\n\n")

    if df_results.empty:
        f.write("Aucun résultat disponible.\n")
    else:
        f.write(df_results.to_string(index=False))
        f.write("\n\n")

        best_model = df_results.loc[df_results["Accuracy"].idxmax()]
        f.write("Meilleur modèle selon l'accuracy :\n")
        f.write(f"Modèle : {best_model['Modèle']}\n")
        f.write(f"Dataset : {best_model['Dataset']}\n")
        f.write(f"Accuracy : {best_model['Accuracy']:.4f}\n")


# ==============================
# 7. Graphique comparatif
# ==============================

if not df_results.empty:
    plt.figure()
    plt.bar(df_results["Modèle"], df_results["Accuracy"])
    plt.xlabel("Modèle")
    plt.ylabel("Accuracy")
    plt.title("Comparaison des modèles MLP, CNN et RNN/LSTM")
    plt.ylim(0, 1)

    for i, value in enumerate(df_results["Accuracy"]):
        plt.text(i, value + 0.01, f"{value:.2f}", ha="center")

    plt.savefig("results/comparaison_accuracy.png")
    plt.close()


# ==============================
# 8. Message final
# ==============================

print("\nFichiers créés :")
print("results/comparaison_modeles.csv")
print("results/comparaison_modeles.txt")
print("results/comparaison_accuracy.png")