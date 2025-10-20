from __future__ import annotations
from typing import List
import lightgbm as lgb
import pandas as pd
from .feature_extraction import batch_extract

FEATURE_COLUMNS = ['has_ip','num_dots','url_length','has_at','has_hyphen','num_subdirs','tld_length']


def load_model(model_path: str) -> lgb.Booster:
    return lgb.Booster(model_file=model_path)


def predict_urls(urls: List[str], model_path: str) -> List[float]:
    model = load_model(model_path)
    features = pd.DataFrame(batch_extract(urls))[FEATURE_COLUMNS]
    probs = model.predict(features)
    return probs.tolist()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--urls', nargs='+', required=True)
    args = parser.parse_args()
    scores = predict_urls(args.urls, args.model)
    for u, s in zip(args.urls, scores):
        print(f'{u}\t{s:.4f}')


