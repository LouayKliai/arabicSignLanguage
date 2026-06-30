import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# 1. Chargement des données
print("--- CHARGEMENT DES DONNÉES ---")
df = pd.read_csv('arabic_signs_augmented.csv')

# Séparer les caractéristiques (X) et les étiquettes (y)
X = df.iloc[:, :-1].values # Toutes les colonnes sauf la dernière
y = df.iloc[:, -1].values  # La dernière colonne (Label)

# 2. Division du dataset (80% entraînement, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 3. Création et Entraînement du modèle
print("--- ENTRAÎNEMENT DU MODÈLE EN COURS ---")
# On utilise 100 arbres de décision
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 4. Évaluation
y_pred = model.predict(X_test)
score = accuracy_score(y_test, y_pred)

print(f"\n✅ PRÉCISION DU MODÈLE : {score * 100:.2f}%")
print("\n--- RAPPORT DÉTAILLÉ ---")
print(classification_report(y_test, y_pred))

# 5. Sauvegarde du modèle
model_filename = 'arabic_sign_model.p'
with open(model_filename, 'wb') as f:
    pickle.dump({'model': model}, f)

print(f"\n💾 MODÈLE SAUVEGARDÉ : {model_filename}")