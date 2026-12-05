import json
import os
import urllib.request

import ollama
import pandas as pd
from datasets import load_dataset

from helpers import load_config

# only the test file, because the full dataset is several GB
TEST_FILE = "hf://datasets/wmt/wmt14/fr-en/test-00000-of-00001.parquet"


def load_sentences(dataset_config):
    dataset = load_dataset("parquet", data_files=TEST_FILE, split="train")
    dataset = dataset.shuffle(seed=dataset_config["seed"])
    dataset = dataset.select(range(dataset_config["number_of_sentences"]))

    rows = []
    for row in dataset:
        pair = row["translation"]
        rows.append({"source": pair["fr"], "reference": pair["en"]})
    return pd.DataFrame(rows)


def build_prompt(prompt, text):
    # replace and not format, because the text can contain { or }
    return prompt.replace("{text}", text)


def translate(text, temperature, config):
    options = dict(config["generation"])
    options["temperature"] = temperature

    response = ollama.chat(
        model=config["model"],
        messages=[{"role": "user", "content": build_prompt(config["prompt"], text)}],
        options=options,
    )
    return response["message"]["content"].strip()


def save_run_info(config):
    # everything we need to run the same experiment again
    with urllib.request.urlopen("http://localhost:11434/api/version") as answer:
        ollama_version = json.load(answer)["version"]

    digest = None
    for model in ollama.list().models:
        if model.model == config["model"]:
            digest = model.digest

    info = {
        "ollama_version": ollama_version,
        "model": config["model"],
        "digest": digest,
        "quantization": ollama.show(config["model"]).details.quantization_level,
        "temperatures": config["temperatures"],
        "generation": config["generation"],
        "prompt": config["prompt"],
        "dataset": config["dataset"],
    }
    with open("outputs/run_info.json", "w", encoding="utf-8") as file:
        json.dump(info, file, indent=2)


def main():
    config = load_config()
    os.makedirs("outputs", exist_ok=True)
    save_run_info(config)
    sentences = load_sentences(config["dataset"])

    for temperature in config["temperatures"]:
        print(f"Temperature {temperature}")
        translations = []
        for text in sentences["source"]:
            translations.append(translate(text, temperature, config))
            if len(translations) % 20 == 0:
                print(f"  {len(translations)}/{len(sentences)}")

        table = sentences.copy()
        table["translation"] = translations
        table.to_csv(f"outputs/temp_{temperature}.csv", index=False)


if __name__ == "__main__":
    main()
