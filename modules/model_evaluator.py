"""
Model Training and Evaluation Module
Automated Dataset Diagnostics and Repair Framework

Enhancements over baseline:
  - ROC-AUC (macro OvR)
  - Macro F1 + Micro F1
  - Class-wise precision/recall/F1
  - Confusion matrix
  - Cohen's Kappa
  - Statistical significance (paired t-test on CV scores)
  - Regression: MAE, RMSE, R²
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import cross_val_score, train_test_split, StratifiedKFold, KFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, cohen_kappa_score,
    mean_squared_error, mean_absolute_error, r2_score,
    classification_report
)
from scipy import stats as scipy_stats
import warnings
warnings.filterwarnings('ignore')


class ModelEvaluator:
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()

    # ------------------------------------------------------------------
    # TARGET / TASK DETECTION
    # ------------------------------------------------------------------
    def detect_target_column(self, df):
        candidates = [c for c in df.columns if c.lower() in {
            'target', 'label', 'class', 'y', 'output', 'result', 'outcome',
            'category', 'promoted', 'churn', 'survived', 'default', 'fraud',
            'diagnosis', 'species', 'purchase', 'clicked', 'converted'
        }]
        if candidates:
            return candidates[0]
        low_card = [c for c in df.columns if 1 < df[c].nunique() <= 20]
        if low_card:
            binary = [c for c in low_card if df[c].nunique() == 2]
            return binary[-1] if binary else low_card[-1]
        last_col = df.columns[-1]
        return last_col if df[last_col].nunique() < 50 else None

    def detect_task_type(self, df, target_col):
        if target_col not in df.columns:
            return None
        target = df[target_col]
        if target.dtype in ['object', 'category'] or target.nunique() <= 20:
            return 'classification'
        return 'regression'

    # ------------------------------------------------------------------
    # DATA PREPARATION
    # ------------------------------------------------------------------
    def prepare_data(self, df):
        df = df.copy()
        target_col = self.detect_target_column(df)
        if target_col is None:
            return None, None, None

        # Encode all object/category columns (including target)
        for col in df.select_dtypes(include=['object', 'category']).columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le

        # Fill any remaining NaN with column median (numeric only)
        for col in df.columns:
            if df[col].isnull().any():
                if pd.api.types.is_numeric_dtype(df[col]):
                    df[col] = df[col].fillna(df[col].median())
                else:
                    df[col] = df[col].fillna(0)

        X = df.drop(columns=[target_col])
        y = df[target_col]
        task = self.detect_task_type(df, target_col)
        return X, y, task

    # ------------------------------------------------------------------
    # MAIN EVALUATION
    # ------------------------------------------------------------------
    def train_and_evaluate(self, df, label='Dataset'):
        X, y, task = self.prepare_data(df)
        if X is None or len(X) < 20:
            return {'error': 'Insufficient data for model training', 'label': label}

        results = {
            'label': label,
            'task': task,
            'rows': int(len(X)),
            'features': int(X.shape[1])
        }

        try:
            X_arr = X.values
            X_scaled = self.scaler.fit_transform(X_arr)

            if task == 'classification':
                results = self._evaluate_classification(results, X_arr, X_scaled, y)
            else:
                results = self._evaluate_regression(results, X_arr, X_scaled, y)

        except Exception as e:
            results['error'] = str(e)

        return results

    # ------------------------------------------------------------------
    # CLASSIFICATION EVALUATION
    # ------------------------------------------------------------------
    def _evaluate_classification(self, results, X_arr, X_scaled, y):
        n_classes = len(set(y))
        n_splits = min(5, n_classes, len(y) // 5)
        if n_splits < 2:
            n_splits = 2

        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

        models = {
            'Random Forest': (
                RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
                X_arr
            ),
            'Logistic Regression': (
                LogisticRegression(max_iter=1000, random_state=42, C=1.0),
                X_scaled
            ),
            'Gradient Boosting': (
                GradientBoostingClassifier(n_estimators=100, random_state=42,
                                           learning_rate=0.1, max_depth=3),
                X_arr
            ),
        }

        model_results = {}
        best_score = -1
        best_model_name = None
        cv_score_arrays = {}  # for statistical comparison

        for name, (model, X_input) in models.items():
            try:
                acc_scores = cross_val_score(model, X_input, y, cv=cv, scoring='accuracy')
                f1_scores = cross_val_score(model, X_input, y, cv=cv, scoring='f1_weighted')

                model_results[name] = {
                    'accuracy': round(float(acc_scores.mean()), 4),
                    'accuracy_std': round(float(acc_scores.std()), 4),
                    'f1_weighted': round(float(f1_scores.mean()), 4),
                    'f1_weighted_std': round(float(f1_scores.std()), 4),
                }
                cv_score_arrays[name] = acc_scores

                if acc_scores.mean() > best_score:
                    best_score = acc_scores.mean()
                    best_model_name = name
            except Exception as e:
                model_results[name] = {'error': str(e)}

        # Detailed metrics on held-out test set using best model
        best_model, best_X = models[best_model_name]
        X_train, X_test, y_train, y_test = train_test_split(
            best_X, y, test_size=0.2, random_state=42, stratify=y
        )
        best_model.fit(X_train, y_train)
        y_pred = best_model.predict(X_test)

        # ROC-AUC (handle binary and multi-class)
        roc_auc = None
        try:
            if hasattr(best_model, 'predict_proba'):
                y_prob = best_model.predict_proba(X_test)
                if n_classes == 2:
                    roc_auc = round(float(roc_auc_score(y_test, y_prob[:, 1])), 4)
                else:
                    roc_auc = round(float(
                        roc_auc_score(y_test, y_prob, multi_class='ovr', average='macro')
                    ), 4)
        except Exception:
            pass

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred).tolist()

        # Class-wise report
        try:
            report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
            # Keep only per-class rows (exclude averages)
            class_metrics = {
                str(k): v for k, v in report.items()
                if k not in ('accuracy', 'macro avg', 'weighted avg')
            }
        except Exception:
            class_metrics = {}

        # Cohen's Kappa
        try:
            kappa = round(float(cohen_kappa_score(y_test, y_pred)), 4)
        except Exception:
            kappa = None

        results['models'] = model_results
        results['best_model'] = best_model_name
        results['cv_scores'] = {k: v.tolist() for k, v in cv_score_arrays.items()}
        results['metrics'] = {
            'accuracy': round(float(accuracy_score(y_test, y_pred)), 4),
            'precision_weighted': round(float(
                precision_score(y_test, y_pred, average='weighted', zero_division=0)), 4),
            'recall_weighted': round(float(
                recall_score(y_test, y_pred, average='weighted', zero_division=0)), 4),
            'f1_weighted': round(float(
                f1_score(y_test, y_pred, average='weighted', zero_division=0)), 4),
            'f1_macro': round(float(
                f1_score(y_test, y_pred, average='macro', zero_division=0)), 4),
            'f1_micro': round(float(
                f1_score(y_test, y_pred, average='micro', zero_division=0)), 4),
            'roc_auc': roc_auc,
            'cohen_kappa': kappa,
        }
        results['confusion_matrix'] = cm
        results['class_metrics'] = class_metrics
        return results

    # ------------------------------------------------------------------
    # REGRESSION EVALUATION
    # ------------------------------------------------------------------
    def _evaluate_regression(self, results, X_arr, X_scaled, y):
        cv = KFold(n_splits=5, shuffle=True, random_state=42)

        models = {
            'Random Forest': (
                RandomForestRegressor(n_estimators=100, random_state=42),
                X_arr
            ),
            'Linear Regression': (
                LinearRegression(),
                X_scaled
            ),
        }

        model_results = {}
        best_r2 = -np.inf
        best_model_name = None

        for name, (model, X_input) in models.items():
            try:
                r2_scores = cross_val_score(model, X_input, y, cv=cv, scoring='r2')
                model_results[name] = {
                    'r2_score': round(float(r2_scores.mean()), 4),
                    'r2_std': round(float(r2_scores.std()), 4),
                }
                if r2_scores.mean() > best_r2:
                    best_r2 = r2_scores.mean()
                    best_model_name = name
            except Exception as e:
                model_results[name] = {'error': str(e)}

        # Detailed metrics on held-out test set
        best_model, best_X = models[best_model_name]
        X_train, X_test, y_train, y_test = train_test_split(
            best_X, y, test_size=0.2, random_state=42
        )
        best_model.fit(X_train, y_train)
        y_pred = best_model.predict(X_test)

        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        mae = float(mean_absolute_error(y_test, y_pred))
        r2 = float(r2_score(y_test, y_pred))

        results['models'] = model_results
        results['best_model'] = best_model_name
        results['metrics'] = {
            'r2_score': round(r2, 4),
            'rmse': round(rmse, 4),
            'mae': round(mae, 4),
        }
        return results

    # ------------------------------------------------------------------
    # COMPARISON WITH STATISTICAL SIGNIFICANCE
    # ------------------------------------------------------------------
    def compare_results(self, before_results, after_results):
        comparison = {
            'before': before_results,
            'after': after_results,
            'improvement': {},
            'statistical_significance': {}
        }

        if 'metrics' not in before_results or 'metrics' not in after_results:
            return comparison

        for metric in before_results['metrics']:
            if metric not in after_results['metrics']:
                continue
            bv = before_results['metrics'][metric]
            av = after_results['metrics'][metric]
            if bv is None or av is None:
                continue
            diff = av - bv
            comparison['improvement'][metric] = {
                'before': bv,
                'after': av,
                'delta': round(diff, 4),
                'delta_pct': round((diff / abs(bv) * 100) if bv != 0 else 0, 2),
                'improved': diff > 0,
                'interpretation': self._interpret_delta(metric, diff)
            }

        # Paired t-test on CV accuracy scores if available
        b_cv = before_results.get('cv_scores', {})
        a_cv = after_results.get('cv_scores', {})
        for model_name in b_cv:
            if model_name in a_cv:
                try:
                    b_scores = np.array(b_cv[model_name])
                    a_scores = np.array(a_cv[model_name])
                    if len(b_scores) == len(a_scores) and len(b_scores) >= 2:
                        t_stat, p_val = scipy_stats.ttest_rel(a_scores, b_scores)
                        comparison['statistical_significance'][model_name] = {
                            't_statistic': round(float(t_stat), 4),
                            'p_value': round(float(p_val), 4),
                            'significant_at_0.05': bool(p_val < 0.05),
                            'interpretation': (
                                'Statistically significant improvement'
                                if p_val < 0.05 and t_stat > 0
                                else 'No statistically significant difference'
                            )
                        }
                except Exception:
                    pass

        return comparison

    def _interpret_delta(self, metric, delta):
        """Human-readable interpretation of metric change."""
        if abs(delta) < 0.001:
            return 'No meaningful change'
        direction = 'improved' if delta > 0 else 'degraded'
        magnitude = 'significantly' if abs(delta) > 0.05 else 'marginally'
        return f'{metric} {magnitude} {direction} by {abs(delta):.4f}'
