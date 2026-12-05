# Step 2: compare the translations with the references, using the metrics of the config

import os

import evaluate
import pandas as pd

from helpers import compute_score, load_config, read_translations


def score_all_temperatures(config, folder="outputs"):
    scores = pd.DataFrame({"temperature": config["temperatures"]})

    for name, settings in config["metrics"].items():
        if not settings["enabled"]:
            continue

        print(f"Computing {name}")
        metric = evaluate.load(name)
        column = []
        for temperature in config["temperatures"]:
            table = read_translations(temperature, folder)
            score = compute_score(
                metric, settings, list(table["translation"]), list(table["reference"])
            )
            column.append(score)
        scores[name] = column

    return scores


def main():
    config = load_config()
    scores = score_all_temperatures(config).round(2)

    os.makedirs("results", exist_ok=True)
    scores.to_csv("results/scores.csv", index=False)
    print(scores.to_string(index=False))


if __name__ == "__main__":
    main()
