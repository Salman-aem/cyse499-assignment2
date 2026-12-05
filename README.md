# CYSE 499 - Assignment 2: Movie Review Sentiment Classifier

Model: TF-IDF + Logistic Regression (balanced class weights, threshold tuned with 5-fold CV on the training set).

Public test accuracy: 76.0%

## Files

- `stage1_notebook.ipynb` - training, saving the model, and public test evaluation
- `model_checkpoint/model.joblib` - saved model
- `model_checkpoint/config.json` - saved threshold
- `public_test_predictions.csv` - public test predictions (`id,predicted_label`)
- `requirements.txt` - Python packages

## How to run

1. Install packages:
   ```
   pip install -r requirements.txt
   ```
2. Put `train.csv` and `public_test.csv` in the same folder as the notebook.
3. Open `stage1_notebook.ipynb` in Jupyter and run all cells.

## Predict with the saved model

```python
import joblib, json, pandas as pd

model = joblib.load("model_checkpoint/model.joblib")
threshold = json.load(open("model_checkpoint/config.json"))["threshold"]

df = pd.read_csv("hidden_test.csv")
df["predicted_label"] = (model.predict_proba(df["text"])[:, 1] >= threshold).astype(int)
df[["id", "predicted_label"]].to_csv("hidden_test_predictions.csv", index=False)
```
