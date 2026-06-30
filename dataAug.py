import os
import cv2
import numpy as np
import random

# --- CONFIGURATION ---
INPUT_DIR = './dataset'       
OUTPUT_DIR = './augmented_data' 
MULTIPLIER = 10  # 1 original -> 11 total images

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

def apply_transforms(image):
    h, w = image.shape[:2]
    
    # 1. Random Rotation (-15 to 15 degrees)
    # We use a white border (255, 255, 255) to match your training set
    angle = random.uniform(-15, 15)
    M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
    image = cv2.warpAffine(image, M, (w, h), borderValue=(255, 255, 255))

    # 2. Random Brightness/Contrast
    # alpha (contrast): 0.9 to 1.1, beta (brightness): -20 to 20
    alpha = random.uniform(0.9, 1.1)
    beta = random.randint(-20, 20)
    image = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

    # 3. Random Horizontal Flip (50% chance)
    if random.random() > 0.5:
        image = cv2.flip(image, 1)

    return image

print("--- Start Augmentation (Pure OpenCV - Version Safe) ---")

for label in sorted(os.listdir(INPUT_DIR)):
    folder_path = os.path.join(INPUT_DIR, label)
    if not os.path.isdir(folder_path):
        continue

    out_folder = os.path.join(OUTPUT_DIR, label)
    os.makedirs(out_folder, exist_ok=True)

    images = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    print(f"Processing '{label}': {len(images)} images found.")

    for img_name in images:
        img_path = os.path.join(folder_path, img_name)
        original = cv2.imread(img_path)
        if original is None: continue

        # Save Original
        cv2.imwrite(os.path.join(out_folder, f"orig_{img_name}"), original)

        # Generate Augmented Versions
        for i in range(MULTIPLIER):
            transformed = apply_transforms(original.copy())
            cv2.imwrite(os.path.join(out_folder, f"aug_{i}_{img_name}"), transformed)

print(f"--- Done! Results saved in: {OUTPUT_DIR} ---")