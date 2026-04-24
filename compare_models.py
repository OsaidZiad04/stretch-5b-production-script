import argparse
import logging
import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

# ==========================================
# 1. إعداد نظام التسجيل (Logging)
# ==========================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# ==========================================
# 2. إعداد واجهة سطر الأوامر (CLI Arguments)
# ==========================================
def parse_args():
    parser = argparse.ArgumentParser(description="Production pipeline for comparing ML models.")
    
    parser.add_argument("--data-path", type=str, required=True, 
                        help="Path to the input dataset (CSV)")
    parser.add_argument("--output-dir", type=str, default="./output", 
                        help="Directory where results and plots are saved")
    parser.add_argument("--n-folds", type=int, default=5, 
                        help="Number of cross-validation folds")
    parser.add_argument("--random-seed", type=int, default=42, 
                        help="Random seed for reproducibility")
    parser.add_argument("--dry-run", action="store_true", 
                        help="Validates the data and prints config without training")
    
    return parser.parse_args()

# ==========================================
# 3. معالجة البيانات
# ==========================================
def load_data(file_path):
    if not os.path.exists(file_path):
        logger.error(f"Data file not found: {file_path}")
        sys.exit(1)
        
    logger.info(f"Loading data from {file_path}...")
    try:
        df = pd.read_csv(file_path)
        logger.info(f"Successfully loaded data: {df.shape[0]} rows, {df.shape[1]} columns.")
        return df
    except Exception as e:
        logger.error(f"Failed to load data: {e}")
        sys.exit(1)

def validate_data(df):
    logger.info("Validating dataset...")
    required_columns = ['churned']
    
    for col in required_columns:
        if col not in df.columns:
            logger.error(f"Missing required column: '{col}'")
            sys.exit(1)
            
    class_dist = df['churned'].value_counts().to_dict()
    logger.info(f"Target class distribution ('churned'): {class_dist}")
    logger.info("Data validation passed successfully.")

# ==========================================
# 4. تدريب وتقييم النماذج
# ==========================================
def train_and_evaluate(df, n_folds, random_seed):
    # تجهيز الميزات (Features) والهدف (Target)
    X = df.drop(columns=['churned'])
    # تحويل المتغيرات الفئوية إن وجدت لتجنب الأخطاء
    X = pd.get_dummies(X, drop_first=True) 
    y = df['churned']

    models = {
        'Decision Tree': DecisionTreeClassifier(class_weight='balanced', random_state=random_seed),
        'Random Forest': RandomForestClassifier(class_weight='balanced', random_state=random_seed),
        'Logistic Regression': LogisticRegression(class_weight='balanced', max_iter=1000, random_state=random_seed)
    }

    logger.info(f"Starting {n_folds}-fold cross-validation for {len(models)} models...")
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_seed)

    results = []
    scoring = ['f1', 'recall', 'precision']

    for name, model in models.items():
        logger.info(f"Training {name}...")
        cv_results = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)

        results.append({
            'Model': name,
            'F1 Score': cv_results['test_f1'].mean(),
            'Recall': cv_results['test_recall'].mean(),
            'Precision': cv_results['test_precision'].mean()
        })

    logger.info("Model training and evaluation complete.")
    return pd.DataFrame(results)

# ==========================================
# 5. حفظ المخرجات (بدون عرض تفاعلي)
# ==========================================
def save_results(results_df, output_dir):
    logger.info(f"Saving results to {output_dir}...")

    # حفظ الجدول كملف CSV
    csv_path = os.path.join(output_dir, 'model_comparison_metrics.csv')
    results_df.to_csv(csv_path, index=False)
    logger.info(f"Saved metrics CSV to: {csv_path}")

    # رسم وحفظ المخطط البياني
    plt.figure(figsize=(10, 6))
    results_melted = results_df.melt(id_vars='Model', var_name='Metric', value_name='Score')
    sns.barplot(x='Model', y='Score', hue='Metric', data=results_melted)
    plt.title('Model Performance Comparison')
    plt.ylim(0, 1)
    
    plot_path = os.path.join(output_dir, 'model_comparison_plot.png')
    plt.savefig(plot_path)
    plt.close() # إغلاق الرسمة لتجنب استهلاك الذاكرة في الإنتاج
    logger.info(f"Saved comparison plot to: {plot_path}")

# ==========================================
# 6. الدالة الرئيسية (Main Execution)
# ==========================================
def main():
    args = parse_args()
    
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
        logger.info(f"Created output directory: {args.output_dir}")

    df = load_data(args.data_path)
    validate_data(df)

    if args.dry_run:
        logger.info("=== DRY RUN MODE ACTIVE ===")
        logger.info("Pipeline Configuration:")
        logger.info(f" - Data Path: {args.data_path}")
        logger.info(f" - Output Directory: {args.output_dir}")
        logger.info(f" - Cross-Validation Folds: {args.n_folds}")
        logger.info(f" - Random Seed: {args.random_seed}")
        logger.info("Dry run complete. Exiting without training models.")
        sys.exit(0)

    # التدريب والتقييم
    results_df = train_and_evaluate(df, args.n_folds, args.random_seed)

    # حفظ النتائج
    save_results(results_df, args.output_dir)

    logger.info("Pipeline executed successfully!")

if __name__ == "__main__":
    main()