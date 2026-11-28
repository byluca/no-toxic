import os

data_dir = 'data'
raw_dir = os.path.join(data_dir, 'raw')
processed_dir = os.path.join(data_dir, 'processed')
interim_dir = os.path.join(data_dir, 'interim')

models_dir = 'models'
reports_dir = 'reports'

featurizer = os.path.join(models_dir, 'featurizer.pkl')
model = os.path.join(models_dir, 'model.pkl')
thresholds = os.path.join(models_dir, 'thresholds.json')

report_categories = os.path.join(reports_dir, 'per_category_metrics.csv')
report_fairness = os.path.join(reports_dir, 'fairness_slices.csv')

seed = 42
labels = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']

# Recall is the priority: catch at least 90% of the truly toxic comments in each category
target_recall = 0.90

# Hyperparameters of the logistic regression
C = 4.0
class_weight = 'balanced'
solver = 'liblinear'
max_iter = 200

run_name = 'trial_demo-wrap'
model_name = 'tfidf-logreg-wrap'

mlflow_experiment_name = 'no-toxic-tfidf-logreg-wrapp'
mlflow_experiment_id_file = '.mlflow_experiment_id'
# Id of the run created by train.py; evaluate.py reopens it so that train and evaluate share one run
mlflow_run_id_file = '.mlflow_run_id'