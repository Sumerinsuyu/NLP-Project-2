# Step 3: plot the score of each metric for each temperature

import matplotlib

matplotlib.use("Agg")  # only save the image, do not open a window
import matplotlib.pyplot as plt
import pandas as pd


def make_plot(scores, path):
    metrics = list(scores.columns)
    metrics.remove("temperature")

    # squeeze=False so that axes is always a 2D array, even with one metric
    figure, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 4), squeeze=False)

    for i in range(len(metrics)):
        chart = axes[0][i]
        chart.plot(scores["temperature"], scores[metrics[i]], marker="o", color="#2a78d6")
        chart.set_title(metrics[i])
        chart.set_xlabel("temperature")
        chart.set_ylabel("score (0-100)")
        chart.set_xticks(scores["temperature"])
        chart.grid(alpha=0.3)

    figure.suptitle("Effect of the temperature on each metric\n(each chart has its own scale)")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    scores = pd.read_csv("results/scores.csv")
    make_plot(scores, "results/temperature_plot.png")
    print("Saved results/temperature_plot.png")


if __name__ == "__main__":
    main()
