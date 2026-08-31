import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer

categories = ["sci.space", "rec.sport.baseball", "comp.graphics"]

newsgroups = fetch_20newsgroups(
    subset="train", categories=categories, remove=("headers", "footers", "quotes")
)
documents = newsgroups.data

vectorizer = CountVectorizer(max_features=10)
X = vectorizer.fit_transform(documents)
word_names = vectorizer.get_feature_names_out()
word_counts = np.asarray(X.sum(axis=0)).flatten()
total_words = np.sum(word_counts)
mle_prob = word_counts / total_words


def map_estimation(alpha):
  return (word_counts + alpha) / (total_words + alpha * len(word_counts))


map_alpha_01 = map_estimation(0.1)
map_alpha_1 = map_estimation(1)
map_alpha_10 = map_estimation(10)

probability_table = pd.DataFrame({
    "Word": word_names,
    "MLE": mle_prob,
    "MAP (α=0.1)": map_alpha_01,
    "MAP (α=1)": map_alpha_1,
    "MAP (α=10)": map_alpha_10,
})
probability_table = probability_table.round(6)

print("========== Estimated Multinomial Probabilities ==========")
print(probability_table)

# Updated to a Grouped Bar Graph
probability_table.set_index("Word").plot(
    kind="bar", figsize=(12, 6), width=0.8, edgecolor="black", linewidth=0.5
)

plt.xlabel("Words")
plt.ylabel("Probability")
plt.title("MLE vs MAP Multinomial Probability Estimation (Bar Graph)")
plt.xticks(rotation=45, ha="right")
plt.legend(title="Estimation Method")
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.show()

print("\n========== Observation ==========")
print("1. MLE estimates probabilities directly from observed word frequencies.")
print("2. MAP estimation applies Dirichlet smoothing using prior information.")
print("3. Small alpha values provide weak smoothing and remain close to MLE.")
print("4. Larger alpha values provide stronger smoothing and reduce extreme probabilities.")
print("\nProgram Executed Successfully.")