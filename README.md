# ML Model Comparison Production Pipeline

A production-quality command-line interface (CLI) tool designed to train, evaluate, and compare multiple machine learning models for predicting telecom churn.

## Project Overview
This project refactors an exploratory machine learning pipeline into a modular, configurable, and well-documented Python script. It follows industry best practices by using structured logging instead of print statements, implementing a robust CLI with `argparse`, and providing a `--dry-run` mode for configuration and data validation.

## Features
* **Modular Design:** Functions for data loading, validation, training, and result saving.
* **Production Logging:** Uses Python's `logging` module with INFO and ERROR levels.
* **Dry Run Mode:** Validate data and see the pipeline configuration without triggering long training processes.
* **Automated Reporting:** Saves comparison metrics (CSV) and performance visualizations (PNG) directly to the output directory.

## Installation

Ensure you have Python 3.8+ installed. You can install the necessary dependencies using pip:

```bash
pip install pandas scikit-learn matplotlib seaborn
```

## CLI Arguments

The script `compare_models.py` accepts the following command-line arguments:

| Argument | Type | Description |
| :--- | :--- | :--- |
| `--data-path` | Required | Path to the input dataset (CSV file). |
| `--output-dir` | Optional | Directory where results and plots are saved (Default: `./output`). |
| `--n-folds` | Optional | Number of stratified cross-validation folds (Default: `5`). |
| `--random-seed` | Optional | Seed for reproducibility (Default: `42`). |
| `--dry-run` | Flag | Validates data and prints configuration without training models. |

## Usage Examples

### 1. Standard Production Run
Run the full pipeline to train models (Decision Tree, Random Forest, Logistic Regression) and save the comparison results:
```bash
python compare_models.py --data-path data/telecom_churn.csv
```

### 2. Validation Run (Dry Run)
Check if the data is valid and see the intended pipeline configuration before committing resources:
```bash
python compare_models.py --data-path data/telecom_churn.csv --dry-run
```

### 3. Custom Experiment
Run a 10-fold cross-validation and save results to a specific folder:
```bash
python compare_models.py --data-path data/telecom_churn.csv --output-dir ./experiments/v1 --n-folds 10
```

## Output Artifacts
After a successful run, the following files will be generated in the output directory:
* `model_comparison_metrics.csv`: A table containing F1, Recall, and Precision for each model.
* `model_comparison_plot.png`: A bar chart visualizing the performance differences.
```