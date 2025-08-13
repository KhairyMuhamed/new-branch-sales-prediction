# 🏪 New Branch Sales Prediction

Predict annual **pieces sold** for a new retail branch using historical multi-branch data.

## Quickstart
```bash
pip install -r requirements.txt
python src/main.py --data data/sample_data.csv --model models/lasso_model.pkl
```
This prints MAE / RMSE / R² and writes a trained model to `models/`.

## Project Structure
- `data/` – anonymized or synthetic CSV (`sample_data.csv` included)
- `src/` – preprocessing, feature engineering, training pipeline
- `notebooks/` – exploratory notebooks (add your `lasso.ipynb` here)
- `models/` – saved models (ignored by git)
- `dashboard_screenshots/` – optional visuals

## Notes
- Do **not** commit real company data. Use anonymized samples only.
- The pipeline auto-detects numeric vs categorical columns and builds a Lasso model.
