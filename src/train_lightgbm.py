from __future__ import annotations
from pathlib import Path
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from .utils import MODELS_DIR

FEATURE_COLUMNS = ['has_ip','num_dots','url_length','has_at','has_hyphen','num_subdirs','tld_length']
TARGET_COLUMN = 'label'


def train_from_csv(csv_path: str | Path, model_name: str = 'lightgbm_model.txt') -> Path:
    df = pd.read_csv(csv_path)
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    train_set = lgb.Dataset(X_train, label=y_train)
    valid_set = lgb.Dataset(X_test, label=y_test)

    params = {
        'objective': 'binary',
        'metric': ['auc', 'binary_logloss'],
        'verbose': -1,
    }

    model = lgb.train(
        params,
        train_set,
        valid_sets=[valid_set],
        num_boost_round=200,
        early_stopping_rounds=20,
    )

    y_pred = (model.predict(X_test, num_iteration=model.best_iteration) > 0.5).astype(int)
    print(classification_report(y_test, y_pred))

    out_path = MODELS_DIR / model_name
    model.save_model(str(out_path))
    return out_path


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True, help='Path to processed features CSV with label column')
    parser.add_argument('--model-name', default='lightgbm_model.txt')
    args = parser.parse_args()
    path = train_from_csv(args.csv, args.model_name)
    print(f'Saved model to {path}')


