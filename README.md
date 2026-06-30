# Arabic Sign Language Recognition — v2

A machine learning system for recognizing **Arabic sign language (ArSL) alphabet letters** from static hand gesture images. Uses **MediaPipe Hand Landmarker** for feature extraction and a **Random Forest classifier** for recognition — covering 32 Arabic letters.

## Pipeline

```
Raw images → Data augmentation → Landmark extraction → Normalization → Random Forest classifier
```

### 1. Data Augmentation (`dataAug.py`)
Generates 10 augmented variants per original image (rotation ±15°, brightness/contrast adjustment, horizontal flip) to expand the small dataset.

### 2. Landmark Extraction (`normalization.py`)
- Applies CLAHE contrast enhancement and upscaling
- Detects 21 3D hand landmarks via MediaPipe Hand Landmarker
- Normalizes coordinates to be translation-invariant (subtract wrist landmark) and scale-invariant (divide by max absolute value)

### 3. Training (`train.py`)
- Loads the extracted landmark CSV (`arabic_signs_normalized.csv`)
- 80/20 stratified train-test split
- Random Forest classifier (100 estimators)
- Evaluates accuracy and per-class metrics

## Setup

```bash
pip install pandas numpy scikit-learn opencv-python mediapipe
```

Update the dataset path in `normalization.py` to point to your augmented data, then:

```bash
python dataAug.py    # generate augmented images
python normalization.py  # extract hand landmarks
python train.py      # train the classifier
```

## Dataset

| Component | Size |
|---|---|
| Original images | ~160 (2–12 per class, 32 classes) |
| Augmented images | ~1,760 (10× per original) |
| Extracted features | 558 samples, 64 columns (63 coords + label) |

**32 Arabic letters:** ain, al, aleff, bb, dal, dha, dhad, fa, gaff, ghain, ha, haa, jeem, kaaf, khaa, la, laam, meem, nun, ra, saad, seen, sheen, ta, taa, thaa, thal, toot, waw, ya, yaa, zay

## Notes

- Class distribution is imbalanced (1–49 samples per class after extraction).
- The original dataset is small — collecting more samples per class would improve accuracy.
- No deployment or inference server is included in this release.
