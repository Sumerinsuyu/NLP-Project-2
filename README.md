# NLP-Project-2

We translate French sentences into English with a local LLM (Ollama), and we measure
the quality of the translations with BLEU, METEOR, chrF and BERTScore. We do it with
several temperatures to see how the temperature changes the scores.

The results and the analysis are in [REPORT.md](REPORT.md).

## Install

You need Python 3.15 and [Ollama](https://ollama.com).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ollama pull llama3.1:8b-instruct-q4_K_M
```

The first run also downloads the test sentences and the BERTScore model (about 1.4 GB).

## Run

Ollama must be running (open the app or run `ollama serve`). Then run the scripts in order:

```bash
python 1_translate.py   # translates everything (slow), saves outputs/
python 2_evaluate.py    # computes the scores, saves results/scores.csv
python 3_plot.py        # saves results/temperature_plot.png
python 4_sentence_scores.py   # scores each sentence, saves results/sentence_scores_<t>.csv
```

`4_sentence_scores.py` gives the score of every metric for each sentence (BLEU is smoothed,
because without it many single sentences get 0). Options:

```bash
python 4_sentence_scores.py --temperature 0.1                   # only one temperature
python 4_sentence_scores.py --temperature 1.0 --diff-bleu-chrf  # also show the sentence where BLEU and chrF disagree the most
python 4_sentence_scores.py --temperature 0.1 --limit 5         # only the first 5 sentences, shown on screen
```

`outputs/examples.csv` lists 5 sentences where chrF and BERTScore disagree, with
the score of each metric for that one sentence.

## Change the settings

Everything is in `config.yaml`.

- **Model, temperatures, seed, prompt, number of sentences:** change them and run all
  the scripts again.
- **Metrics:** change them and run the scripts again from `2_evaluate.py`. There is no
  need to translate again.

To turn off a metric, write `enabled: false`.

To add another metric from Hugging Face `evaluate`, add a block. For example for TER
(for this one, a lower score is better):

```yaml
  ter:
    enabled: true
    result_key: score   # name of the score in the result of evaluate
    multiply_by: 1      # 100 if the score is between 0 and 1
    options: {}         # extra settings given to the metric
```
