import argparse, json
from pathlib import Path
from src.model_training import train_and_evaluate

def main():
    parser = argparse.ArgumentParser(description='Train Lasso model for new branch sales prediction.')
    parser.add_argument('--data', default='data/sample_data.csv', help='Path to CSV dataset')
    parser.add_argument('--model', default='models/lasso_model.pkl', help='Output path for model')
    args = parser.parse_args()

    metrics = train_and_evaluate(args.data, args.model)
    print(json.dumps(metrics, indent=2))

if __name__ == '__main__':
    main()
