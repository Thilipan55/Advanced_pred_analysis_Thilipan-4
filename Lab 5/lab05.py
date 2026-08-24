# Core imports
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


df = pd.read_csv("Tweets.csv")

df = df[["tweet_id", "text", "airline_sentiment", "airline"]].dropna()

def clean_tweet(text):
    text = re.sub(r"https?://\S+|www\.\S+", " <URL> ", str(text))
    text = re.sub(r"@\w+", " <USER> ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["text"].apply(clean_tweet)

X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"],
    df["airline_sentiment"],
    test_size=0.20,
    random_state=42,
    stratify=df["airline_sentiment"]
)

dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)

dummy_pred = dummy.predict(X_test)

print("Dummy Macro F1:",
      f1_score(y_test, dummy_pred, average="macro"))


analyzer = SentimentIntensityAnalyzer()

def vader_predict(text):
    score = analyzer.polarity_scores(text)["compound"]
    if score >= 0.05:
        return "positive"
    elif score <= -0.05:
        return "negative"
    return "neutral"

vader_pred = X_test.apply(vader_predict)

print("VADER Macro F1:",
      f1_score(y_test, vader_pred, average="macro"))


models = {
    "MultinomialNB": Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.98,
            sublinear_tf=True
        )),
        ("clf", MultinomialNB(alpha=0.5))
    ]),

    "LogisticRegression": Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.98,
            sublinear_tf=True
        )),
        ("clf", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "LinearSVC": Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.98,
            sublinear_tf=True
        )),
        ("clf", LinearSVC(
            class_weight="balanced",
            random_state=42
        ))
    ])
}


cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []

for name, model in models.items():

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "macro_f1": "f1_macro",
            "weighted_f1": "f1_weighted",
            "accuracy": "accuracy"
        },
        n_jobs=-1
    )

    results.append({
        "model": name,
        "macro_f1": scores["test_macro_f1"].mean(),
        "macro_f1_sd": scores["test_macro_f1"].std(),
        "weighted_f1": scores["test_weighted_f1"].mean(),
        "accuracy": scores["test_accuracy"].mean()
    })

results = pd.DataFrame(results)

print(results)

best_name = results.loc[
    results["macro_f1"].idxmax(),
    "model"
]

best_model = models[best_name]

print("\nBest model:", best_name)

best_model.fit(X_train, y_train)

pred = best_model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, pred, digits=4))

print("Accuracy:",
      accuracy_score(y_test, pred))

print("Macro F1:",
      f1_score(y_test, pred, average="macro"))

print("Weighted F1:",
      f1_score(y_test, pred, average="weighted"))

counts = df["airline_sentiment"].value_counts()

plt.figure(figsize=(7, 5))
plt.bar(counts.index, counts.values)
plt.title("Tweet Sentiment Class Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Tweets")
plt.tight_layout()
plt.show()

lengths = df["clean_text"].str.len()

plt.figure(figsize=(7, 5))
plt.hist(lengths, bins=50)
plt.title("Tweet Length Distribution")
plt.xlabel("Tweet Length")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))

plt.bar(
    results["model"],
    results["macro_f1"],
    yerr=results["macro_f1_sd"],
    capsize=5
)

plt.ylabel("Macro F1")
plt.title("Cross-Validation Model Comparison")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()

labels = ["negative", "neutral", "positive"]

cm = confusion_matrix(
    y_test,
    pred,
    labels=labels
)

plt.figure(figsize=(6, 5))

plt.imshow(cm, cmap="Blues")

plt.xticks(range(3), labels)
plt.yticks(range(3), labels)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

for i in range(3):
    for j in range(3):
        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )

plt.colorbar()
plt.tight_layout()
plt.show()

cm_norm = cm / cm.sum(axis=1, keepdims=True)

plt.figure(figsize=(6, 5))

plt.imshow(cm_norm, cmap="Blues")

plt.xticks(range(3), labels)
plt.yticks(range(3), labels)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Row-Normalized Confusion Matrix")

for i in range(3):
    for j in range(3):
        plt.text(
            j,
            i,
            f"{cm_norm[i, j]:.2f}",
            ha="center",
            va="center"
        )

plt.colorbar()
plt.tight_layout()
plt.show()

precision, recall, f1, _ = precision_recall_fscore_support(
    y_test,
    pred,
    labels=labels,
    zero_division=0
)

x = np.arange(3)
width = 0.25

plt.figure(figsize=(8, 5))

plt.bar(x - width, precision, width, label="Precision")
plt.bar(x, recall, width, label="Recall")
plt.bar(x + width, f1, width, label="F1")

plt.xticks(x, labels)
plt.ylim(0, 1)
plt.ylabel("Score")
plt.title("Per-Class Precision, Recall and F1")
plt.legend()

plt.tight_layout()
plt.show()