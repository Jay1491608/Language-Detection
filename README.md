# Language Detection

A small machine learning project for detecting the language of short text samples , (Train using NLP (TF-IDF and LogisticRegression))

## Purpose

- Train a classifier on labeled text data to predict the language of new input.
- Provide a simple app and web UI to try predictions locally.

## Project structure

- [app.py](app.py) — Simple application to serve predictions (may use Flask or a minimal HTTP server).
- [train.py](train.py) — Training script: preprocesses `dataset.csv`, trains a model, and (optionally) saves a serialized model.
- [dataset.csv](dataset.csv) — Labeled dataset of text samples and their language labels.
- [index.html](index.html) — Minimal web UI to submit text and view predicted language.
- [requirements.txt](requirements.txt) — Python dependencies.

## Quick setup

1. Create and activate a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Train the model:

```bash
python train.py
```

(If the training script saves a model file, it will appear in the repository root or a `models/` folder.)

4. Run the app locally:

```bash
python app.py
```

Then open `index.html` in a browser or navigate to the local server (e.g., http://localhost:5000) if the app serves the UI.

## Notes

- `dataset.csv` should contain two columns: one for the text and one for the language label. Adjust `train.py` if your column names differ.
- The exact behavior (model type, save path, server port) depends on the implementations in `train.py` and `app.py`.
