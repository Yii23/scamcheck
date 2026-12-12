"""Train the spam classifier and export it as JSON for the browser."""
import json
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

SEED = 42
TOKEN = re.compile(r"[a-z]{2,}|[0-9]+|[£$€!]")


def tokenize(text):
    """Must match tokenize() in model.js. Numbers become their length, so 'num5' = a short code."""
    return ["num%d" % min(len(t), 12) if t[0].isdigit() else t for t in TOKEN.findall(text.lower())]


def vectorizer():
    return TfidfVectorizer(analyzer=ngrams, min_df=2, sublinear_tf=True)


def ngrams(text):
    words = tokenize(text)
    return words + [a + " " + b for a, b in zip(words, words[1:])]


def main():
    data = pd.read_csv("data/sms.tsv", sep="\t", names=["label", "text"], quoting=3)
    data = data.drop_duplicates(subset="text")
    y = (data.label == "spam").astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        data.text, y, test_size=0.2, stratify=y, random_state=SEED)

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    candidates = {
        "naive_bayes": (MultinomialNB(), {"model__alpha": [0.05, 0.1, 0.5]}),
        "logistic_regression": (LogisticRegression(max_iter=2000, class_weight="balanced"),
                                {"model__C": [1, 3, 10, 30]}),
    }
    searches = {}
    for name, (model, grid) in candidates.items():
        search = GridSearchCV(Pipeline([("tfidf", vectorizer()), ("model", model)]),
                              grid, scoring="f1", cv=cv)
        searches[name] = search.fit(x_train, y_train)
        print(f"{name}: cross-validation F1 {search.best_score_:.3f} {search.best_params_}")

    # The browser app uses logistic regression so every decision can be explained.
    best = searches["logistic_regression"].best_estimator_
    predicted = best.predict(x_test)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, predicted, average="binary")
    tn, fp, fn, tp = confusion_matrix(y_test, predicted).ravel()
    tfidf, model = best["tfidf"], best["model"]
    terms = tfidf.get_feature_names_out()
    exported = {
        "intercept": float(model.intercept_[0]),
        "terms": {t: [round(float(i), 5), round(float(w), 5)]
                  for t, i, w in zip(terms, tfidf.idf_, model.coef_[0])},
        "metrics": {"precision": round(float(precision), 3), "recall": round(float(recall), 3),
                    "f1": round(float(f1), 3), "test_size": len(y_test), "total": len(data),
                    "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
                    "cv_f1_logreg": round(float(searches["logistic_regression"].best_score_), 3),
                    "cv_f1_nb": round(float(searches["naive_bayes"].best_score_), 3)},
    }
    with open("model.json", "w") as f:
        json.dump(exported, f, separators=(",", ":"))
    print(exported["metrics"])

    # Fixtures let the JavaScript tests prove the browser matches scikit-learn.
    sample = list(x_test[:50])
    with open("tests/parity.json", "w") as f:
        json.dump([[t, float(p)] for t, p in zip(sample, best.predict_proba(sample)[:, 1])], f)


if __name__ == "__main__":
    main()
