import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay


# ==============================
# 1. Configuration
# ==============================

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device utilisé :", device)

os.makedirs("data", exist_ok=True)
os.makedirs("results/rnn", exist_ok=True)


# ==============================
# 2. Chargement du dataset Digits
# ==============================

digits = load_digits()

X = digits.images          # forme : (1797, 8, 8)
y = digits.target          # classes 0 à 9

print("Dimensions des images :", X.shape)
print("Dimensions des labels :", y.shape)
print("Classes :", np.unique(y))


# Sauvegarde du dataset en CSV pour documentation
df_digits = pd.DataFrame(digits.data)
df_digits["target"] = y
df_digits.to_csv("data/digits.csv", index=False)

print("Dataset digits sauvegardé dans : data/digits.csv")


# ==============================
# 3. Préparation séquentielle
# ==============================

# Chaque image 8x8 est interprétée comme une séquence :
# 8 lignes temporelles, chaque ligne contient 8 features.
# Forme finale pour LSTM : (batch, seq_len=8, input_size=8)

X = X / 16.0

print("\nExemple de forme séquentielle :")
print("Une image devient une séquence de forme :", X[0].shape)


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
# 5. Conversion en tenseurs PyTorch
# ==============================

X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

y_train_tensor = torch.tensor(y_train, dtype=torch.long)
y_val_tensor = torch.tensor(y_val, dtype=torch.long)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

print("\nTenseurs créés :")
print("X_train_tensor :", X_train_tensor.shape)
print("y_train_tensor :", y_train_tensor.shape)
print("X_val_tensor :", X_val_tensor.shape)
print("y_val_tensor :", y_val_tensor.shape)
print("X_test_tensor :", X_test_tensor.shape)
print("y_test_tensor :", y_test_tensor.shape)


# ==============================
# 6. DataLoaders
# ==============================

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)


# ==============================
# 7. Définition du modèle LSTM
# ==============================

class LSTMClassifier(nn.Module):
    def __init__(self, input_size=8, hidden_size=64, num_layers=2, num_classes=10):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3,
            bidirectional=True
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        # x : (batch, seq_len, input_size)
        outputs, (hidden, cell) = self.lstm(x)

        # On prend la dernière sortie temporelle
        last_output = outputs[:, -1, :]

        logits = self.classifier(last_output)
        return logits


model = LSTMClassifier().to(device)

print("\nArchitecture LSTM :")
print(model)


# ==============================
# 8. Loss et optimiseur
# ==============================

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)


# ==============================
# 9. Entraînement
# ==============================

epochs = 50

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

        # Gradient clipping utile pour les modèles récurrents
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        total_train_loss += loss.item()

        preds = torch.argmax(logits, dim=1)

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

            preds = torch.argmax(logits, dim=1)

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
# 10. Évaluation sur test
# ==============================

model.eval()
test_preds = []
test_targets = []

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        logits = model(X_batch)
        preds = torch.argmax(logits, dim=1)

        test_preds.extend(preds.cpu().numpy())
        test_targets.extend(y_batch.cpu().numpy())

test_acc = accuracy_score(test_targets, test_preds)

rapport_classification = classification_report(
    test_targets,
    test_preds
)

print("\nAccuracy LSTM sur test :", test_acc)

print("\nRapport de classification LSTM :")
print(rapport_classification)


# ==============================
# 11. Sauvegarde des métriques
# ==============================

with open("results/rnn/metrics_rnn.txt", "w", encoding="utf-8") as f:
    f.write("Résultats du modèle LSTM - Digits Dataset\n")
    f.write("=========================================\n\n")
    f.write(f"Accuracy sur test : {test_acc:.4f}\n\n")
    f.write("Rapport de classification :\n")
    f.write(rapport_classification)


# ==============================
# 12. Courbe Loss
# ==============================

plt.figure()
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("LSTM - Courbe de Loss")
plt.legend()
plt.savefig("results/rnn/rnn_courbe_loss.png")
plt.close()


# ==============================
# 13. Courbe Accuracy
# ==============================

plt.figure()
plt.plot(train_accuracies, label="Train Accuracy")
plt.plot(val_accuracies, label="Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("LSTM - Courbe d'Accuracy")
plt.legend()
plt.savefig("results/rnn/rnn_courbe_accuracy.png")
plt.close()


# ==============================
# 14. Matrice de confusion
# ==============================

cm = confusion_matrix(test_targets, test_preds)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.title("LSTM - Matrice de confusion")
plt.savefig("results/rnn/rnn_matrice_confusion.png")
plt.close()


# ==============================
# 15. Sauvegarde du modèle
# ==============================

torch.save(model.state_dict(), "results/rnn/rnn_digits_model.pth")

print("\nModèle LSTM sauvegardé dans : results/rnn/rnn_digits_model.pth")
print("Résultats LSTM sauvegardés dans : results/rnn/")