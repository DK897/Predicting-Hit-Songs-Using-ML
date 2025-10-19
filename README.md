# Predicting-Hit-Songs-Using-ML

This project implements the methods described in the CS229 paper "Predicting Hit Songs Using Repeated Chorus" to predict song popularity from audio features.

## Project Description

The goal is to build and evaluate various machine learning models (Logistic Regression, SVM, Neural Networks) to classify songs as "hits" or "not hits" based on features extracted from their choruses using the librosa library.

## Setup Instructions

1. **Clone the repository:**

    ```bash
    git clone https://github.com/your-username/HitSongPredictor.git
    cd HitSongPredictor
    ```

2. **Create and activate a virtual environment:**

    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3. **Install dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

## How to Run

1. **Data Collection & Feature Extraction:**
    *Place raw audio files in `data/raw/`.*
    Run the feature engineering pipeline:

    ```bash
    python src/features/build_features.py
    ```

2. **Model Training:**
    Run the model training script:

    ```bash
    python src/models/train_model.py
    ```

3. **Explore Results:**
    Check the trained models in the `/models` directory and review the exploratory analysis in `/notebooks`.
