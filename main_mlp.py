import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch

from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay


# ==============================
# 1. Configuration
# ==============================

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device utilisé :", device)

os.makedirs("results", exist_ok=True)


# ==============================
# 2. Chargement du dataset
# ==============================

df = pd.read_csv("data/breast_cancer.csv")

print("\nDataset chargé")
print("Dimensions :", df.shape)
print(df.head())


# ==============================
# 3. Séparation X / y
# ==============================

X = df.drop("target", axis=1)
y = df["target"]

print("\nX :", X.shape)
print("y :", y.shape)


# ==============================
# 4. Split train / validation / test
# ==============================

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.125,
    random_state=42,
    stratify=y_train_val
)

print("\nTaille train :", X_train.shape)
print("Taille validation :", X_val.shape)
print("Taille test :", X_test.shape)


# ==============================
# 5. Normalisation
# ==============================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)


# ==============================
# 6. Conversion en tenseurs PyTorch
# ==============================

X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)

y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)
y_val_tensor = torch.tensor(y_val.values, dtype=torch.float32).view(-1, 1)
y_test_tensor = torch.tensor(y_test.values, dtype=torch.float32).view(-1, 1)


# ==============================
# 7. DataLoaders
# ==============================

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)


# ==============================
# 8. Définition du modèle MLP
# ==============================

class MLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.model(x)


input_dim = X_train.shape[1]
model = MLP(input_dim).to(device)

print("\nModèle MLP :")
print(model)


# ==============================
# 9. Loss et optimiseur
# ==============================

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)


# ==============================
# 10. Entraînement
# ==============================

epochs = 100

train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []

for epoch in range(epochs):
    # ----- Entraînement -----
    model.train()
    total_train_loss = 0
    train_preds = []
    train_targets = []

    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        logits = model(X_batch)
        loss = criterion(logits, y_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_train_loss += loss.item()

        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).float()

        train_preds.extend(preds.cpu().numpy())
        train_targets.extend(y_batch.cpu().numpy())

    avg_train_loss = total_train_loss / len(train_loader)
    train_acc = accuracy_score(train_targets, train_preds)

    # ----- Validation -----
    model.eval()
    total_val_loss = 0
    val_preds = []
    val_targets = []

    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(X_batch)
            loss = criterion(logits, y_batch)

            total_val_loss += loss.item()

            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()

            val_preds.extend(preds.cpu().numpy())
            val_targets.extend(y_batch.cpu().numpy())

    avg_val_loss = total_val_loss / len(val_loader)
    val_acc = accuracy_score(val_targets, val_preds)

    train_losses.append(avg_train_loss)
    val_losses.append(avg_val_loss)
    train_accuracies.append(train_acc)
    val_accuracies.append(val_acc)

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )


# ==============================
# 11. Évaluation finale sur test
# ==============================

model.eval()
test_preds = []
test_targets = []

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        logits = model(X_batch)
        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).float()

        test_preds.extend(preds.cpu().numpy())
        test_targets.extend(y_batch.cpu().numpy())

test_acc = accuracy_score(test_targets, test_preds)

print("\nAccuracy sur test :", test_acc)

rapport_classification = classification_report(
    test_targets,
    test_preds,
    target_names=["Malin", "Bénin"]
)

print("\nRapport de classification :")
print(rapport_classification)

# Sauvegarder les métriques dans un fichier texte
with open("results/mlp/metrics.txt", "w", encoding="utf-8") as f:
    f.write("Résultats du modèle MLP - Breast Cancer Dataset\n")
    f.write("================================================\n\n")
    f.write(f"Accuracy sur test : {test_acc:.4f}\n\n")
    f.write("Rapport de classification :\n")
    f.write(rapport_classification)

# ==============================
# 12. Courbes Loss
# ==============================

plt.figure()
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Courbe de Loss")
plt.legend()
plt.savefig("results/mlp/courbe_loss.png")
plt.close()


# ==============================
# 13. Courbes Accuracy
# ==============================

plt.figure()
plt.plot(train_accuracies, label="Train Accuracy")
plt.plot(val_accuracies, label="Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Courbe d'Accuracy")
plt.legend()
plt.savefig("results/mlp/courbe_accuracy.png")
plt.close()


# ==============================
# 14. Matrice de confusion
# ==============================

cm = confusion_matrix(test_targets, test_preds)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Malin", "Bénin"]
)

disp.plot()
plt.title("Matrice de confusion - Test")
plt.savefig("results/mlp/matrice_confusion.png")
plt.close()


# ==============================
# 15. Sauvegarde du modèle
# ==============================

torch.save(model.state_dict(), "results/mlp_breast_cancer_model.pth")

print("\nModèle sauvegardé dans : results/mlp_breast_cancer_model.pth")
print("Courbe loss sauvegardée : results/mlp/courbe_loss.png")
print("Courbe accuracy sauvegardée : results/mlp/courbe_accuracy.png")
print("Matrice de confusion sauvegardée : results/mlp/matrice_confusion.png")