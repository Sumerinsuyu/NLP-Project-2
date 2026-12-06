# Step 4: score each sentence with every metric of the config, to look for examples

import argparse
import copy
import os

import evaluate

from helpers import compute_score, load_config, read_translations


def read_arguments(config):
    parser = argparse.ArgumentParser(description="Score each sentence with every metric.")
    parser.add_argument(
        "--temperature", type=float, help="only score this temperature (default: all of them)"
    )
    parser.add_argument(
        "--diff-bleu-chrf",
        action="store_true",
        help="also show the sentence where BLEU and chrF disagree the most",
    )
    parser.add_argument(
        "--limit", type=int, help="only score the first N sentences and show them on screen"
    )
    arguments = parser.parse_args()

    if arguments.limit is not None and arguments.limit < 1:
        parser.error("--limit must be at least 1")

    if arguments.temperature is not None and arguments.temperature not in config["temperatures"]:
        parser.error(f"--temperature must be one of {config['temperatures']}")

    if arguments.diff_bleu_chrf:
        for name in ["bleu", "chrf"]:
            if name not in config["metrics"] or not config["metrics"][name]["enabled"]:
                parser.error(f"--diff-bleu-chrf needs {name}, please enable it in config.yaml")

    return arguments


def score_each_sentence(table, config):
    for name, settings in config["metrics"].items():
        if not settings["enabled"]:
            continue

        settings = copy.deepcopy(settings)
        if name == "bleu":
            # without smoothing, bleu is 0 for a lot of single sentences
            settings["options"]["smooth"] = True

        print(f"  Computing {name}")
        metric = evaluate.load(name)
        scores = []
        for translation, reference in zip(table["translation"], table["reference"]):
            scores.append(compute_score(metric, settings, [translation], [reference]))
        table[name] = scores

    return table.round(2)


def show_scores(table, config):
    metrics = [name for name in config["metrics"] if config["metrics"][name]["enabled"]]
    for i, row in table.iterrows():
        print(f"\n  {i + 1}. {row['source']}")
        print(f"     Reference:   {row['reference']}")
        print(f"     Translation: {row['translation']}")
        print("     " + " | ".join(f"{name} {row[name]}" for name in metrics))


def show_biggest_difference(table):
    # one sentence only, so we take the absolute difference between the two scores
    difference = (table["chrf"] - table["bleu"]).abs()
    row = table.loc[difference.idxmax()]

    print("\nSentence where BLEU and chrF disagree the most:")
    print(f"  Source:      {row['source']}")
    print(f"  Reference:   {row['reference']}")
    print(f"  Translation: {row['translation']}")
    print(f"  BLEU {row['bleu']}, chrF {row['chrf']} (difference {difference.max():.2f})")


def main():
    config = load_config()
    arguments = read_arguments(config)

    if arguments.temperature is None:
        temperatures = config["temperatures"]
    else:
        # take the value from the config, so the file name matches outputs/temp_<t>.csv
        temperatures = [t for t in config["temperatures"] if t == arguments.temperature]

    os.makedirs("results", exist_ok=True)
    for temperature in temperatures:
        print(f"Temperature {temperature}")
        table = read_translations(temperature)
        path = f"results/sentence_scores_{temperature}.csv"
        if arguments.limit is not None:
            # every temperature file has the same sentences in the same order,
            # so the first N rows are the same sentences at each temperature
            table = table.head(arguments.limit)
            # another file name, so we do not replace the file with all the sentences
            path = f"results/sentence_scores_{temperature}_first{arguments.limit}.csv"

        table = score_each_sentence(table, config)
        table.to_csv(path, index=False)
        print(f"  Saved {len(table)} sentences in {path}")

        if arguments.limit is not None:
            show_scores(table, config)

        if arguments.diff_bleu_chrf:
            show_biggest_difference(table)


if __name__ == "__main__":
    main()
