🏪 New Branch Sales Prediction
This project predicts the annual number of pieces sold for a new retail branch before it opens, using historical sales data and branch attributes.

The goal is to support data-driven decision-making for:

Setting realistic sales targets

Planning optimal stock allocation

Avoiding overstocking or stockouts

Evaluating potential branch locations before investment

📌 Business Context
In retail, opening a new branch is a high-cost, high-risk decision. Traditionally, sales expectations are based on experience or rough estimates, which can lead to inventory issues and missed revenue opportunities.

This project applies predictive analytics to replace guesswork with accurate forecasts — ensuring each new branch starts with the right targets and inventory plan.

🛠 Solution Overview
Using historical data from 30+ branches, the pipeline:

Cleans & prepares data – handles missing values, encodes categories, treats outliers

Engineers features – creates seasonal sales ratios, sales per display area, and location-based metrics

Selects features – correlation analysis to keep relevant predictors

Bootstraps samples – improves model robustness and generalization

Trains a model – Lasso Regression to predict annual sales, chosen for its ability to handle many features and perform regularization

Evaluates performance – reports MAE, RMSE, and R² to measure accuracy

📊 Project Workflow
1. Feature Selection

2. Dealing With Outliers

3. Bootstrapping

4. Model Selection

5. Model Output

📈 Business Impact
Improved forecast accuracy for new branch sales

Reduced inventory mismatch (overstock/stockout) risk

Better ROI prediction for branch openings

Enhanced strategic planning for retail expansion

🛠 Tech Stack
Languages: Python (pandas, NumPy, scikit-learn)

Database: SQL Server

Visualization: Power BI

Model: Lasso Regression

Version Control: Git/GitHub

🚀 How to Run Locally
bash
Copy
Edit
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run training with sample data
python src/main.py --data data/sample_data.csv --model models/lasso_model.pkl
📜 License
MIT License – Free for personal or commercial use with attribution.
