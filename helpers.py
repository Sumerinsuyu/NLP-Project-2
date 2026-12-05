import os

import numpy as np
import pandas as pd
import yaml


def load_config():
    with open("config.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


def read_translations(temperature, folder="outputs"):
    path = f"{folder}/temp_{temperature}.csv"
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} does not exist, run 1_translate.py first")

    # keep_default_na=False because pandas would read an empty translation as NaN
    return pd.read_csv(path, keep_default_na=False)


def compute_score(metric, settings, predictions, references):
    total = len(predictions)

    # bertscore crashes when a translation is empty, so we remove the empty ones here
    # and count them as 0 at the end
    if metric.name == "bert_score":
        pairs = [(p, r) for p, r in zip(predictions, references) if p != ""]
        predictions = [p for p, r in pairs]
        references = [r for p, r in pairs]

    # bleu crashes (division by zero) when there is no text at all
    if metric.name in ["bleu", "bert_score"] and "".join(predictions) == "":
        return 0.0

    result = metric.compute(
        predictions=predictions, references=references, **settings["options"]
    )

    # bertscore gives one score per sentence, the others give only one number
    # np.mean works for both
    score = np.mean(result[settings["result_key"]])
    if metric.name == "bert_score":
        score = score * len(predictions) / total
    return float(score * settings["multiply_by"])
