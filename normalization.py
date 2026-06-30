import os
import cv2
import pandas as pd
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- CONFIGURATION ---
model_path = 'hand_landmarker.task'
DATASET_PATH = r"/home/lou/ArabSignLanguage/v2/augmented_data"

# Configuration ultra-sensible pour les petites images du ArASL
options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=model_path),
    running_mode=vision.RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.1, # Seuil très bas pour accepter le grain
    min_hand_presence_confidence=0.1
)

output_data = []

# Initialisation de l'outil de contraste pour les images sombres/grises
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))

with vision.HandLandmarker.create_from_options(options) as landmarker:
    print("--- DÉMARRAGE DE L'EXTRACTION OPTIMISÉE ---")
    
    if not os.path.exists(DATASET_PATH):
        print(f"ERREUR : Chemin introuvable -> {DATASET_PATH}")
    else:
        labels = [d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))]
        total_classes = len(labels)
        print(f"Classes trouvées : {total_classes}")

        # --- BOUCLE PRINCIPALE ---
        for idx, label in enumerate(labels):
            label_path = os.path.join(DATASET_PATH, label)
            images = [f for f in os.listdir(label_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            images_to_process = images[:800]
            num_imgs = len(images_to_process)
            
            print(f"\n[{idx+1}/{total_classes}] Classe : {label.upper()}")
            
            for i, img_name in enumerate(images_to_process):
                print(f"   > Image {i+1}/{num_imgs}", end="\r")
                
                img_path = os.path.join(label_path, img_name)
                image = cv2.imread(img_path)
                if image is None: continue

                # --- PRÉ-TRAITEMENT POUR PETITES IMAGES ---
                # 1. Conversion en gris pour améliorer le contraste
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                # 2. Égalisation du contraste (CLAHE)
                contrast_img = clahe.apply(gray)
                # 3. Retour en RGB (MediaPipe demande du RGB)
                image_final = cv2.cvtColor(contrast_img, cv2.COLOR_GRAY2RGB)
                # 4. Agrandissement (Resize x3) pour aider le détecteur
                image_final = cv2.resize(image_final, (0,0), fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

                # Conversion en format MediaPipe
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_final)
                
                # Détection
                detection_result = landmarker.detect(mp_image)

                if detection_result.hand_landmarks:
                    hand_lms = detection_result.hand_landmarks[0]
                    
                    # Extraction et Normalisation
                    # (On utilise les coordonnées normalisées 0.0 à 1.0 de MediaPipe)
                    bx, by, bz = hand_lms[0].x, hand_lms[0].y, hand_lms[0].z
                    temp_coords = [[lm.x - bx, lm.y - by, lm.z - bz] for lm in hand_lms]
                    
                    # Mise à l'échelle (Scale Invariance)
                    flat_coords = np.array(temp_coords).flatten()
                    max_value = np.abs(flat_coords).max()
                    if max_value > 0:
                        flat_coords = flat_coords / max_value
                    
                    row = list(flat_coords)
                    row.append(label)
                    output_data.append(row)

# Sauvegarde
print("\n\n--- FIN DU TRAITEMENT ---")
if output_data:
    df = pd.DataFrame(output_data)
    # Nommer les colonnes pour s'y retrouver plus tard (facultatif)
    # df.columns = [f'coord_{i}' for i in range(len(df.columns)-1)] + ['label']
    df.to_csv('arabic_signs_normalized.csv', index=False)
    print(f"✅ SUCCÈS : Fichier créé avec {len(df)} exemples.")
    print(f"Moyenne de détection : {(len(df)/(total_classes*800))*100:.1f}%")
else:
    print("❌ ÉCHEC : Aucune main détectée. Vérifiez la qualité des images.")