import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    f1_score,
    ConfusionMatrixDisplay,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .config import SEEDS, TABLES, FIGURES, ARTIFACTS, MAX_FEATURES
from .data import load_reviews, split_data
from .representations import fit_sparse, train_word2vec, average_vectors
from .models import get_models
from .evaluation import classification_metrics, rouge_scores
from .preprocessing import clean_text
from .summarization import extractive_summary, split_sentences
from .similarity import manual_cosine, jaccard_similarity, retrieve_similar


def make_folders():
    for folder in [TABLES, FIGURES, ARTIFACTS]:
        folder.mkdir(parents=True, exist_ok=True)


def save_dataset_profile(df):
    counts = df["sentiment"].value_counts()
    profile = pd.DataFrame([
        {"item": "Original dataset rows", "value": len(df) + df.attrs.get("neutral_rows_excluded", 0) + df.attrs.get("conflicting_rows_excluded", 0)},
        {"item": "Binary reviews used", "value": len(df)},
        {"item": "Positive reviews used", "value": int(counts.get("positive", 0))},
        {"item": "Negative reviews used", "value": int(counts.get("negative", 0))},
        {"item": "Neutral reviews excluded", "value": df.attrs.get("neutral_rows_excluded", 0)},
        {"item": "Conflicting text groups excluded", "value": df.attrs.get("conflicting_text_groups_excluded", 0)},
        {"item": "Rows in conflicting groups excluded", "value": df.attrs.get("conflicting_rows_excluded", 0)},
        {"item": "Unique review texts", "value": df["Text"].nunique()},
    ])
    profile.to_csv(TABLES / "dataset_profile.csv", index=False)


def save_confusion_matrix(y_true, y_pred, filename, title):
    labels = ["negative", "positive"]
    display = ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=labels,
        display_labels=labels,
        cmap="Blues",
        values_format="d"
    )
    display.ax_.set_title(title)
    display.figure_.tight_layout()
    display.figure_.savefig(FIGURES / filename, dpi=200)
    plt.close(display.figure_)


def run_classification_experiments(df):
    rows = []
    saved_predictions = False

    for seed in SEEDS:
        print(f"\nStarting classification experiments - seed {seed}")
        train, val, test = split_data(df, seed)

        y_train = train["sentiment"]
        y_test = test["sentiment"]
        train_texts = train["Text"].astype(str).tolist()
        test_texts = test["Text"].astype(str).tolist()

        for representation in ["bow", "tfidf"]:
            print(f"Representation: {representation}")
            vectorizer, X_train = fit_sparse(
                train_texts,
                representation,
                max_features=MAX_FEATURES
            )
            X_test = vectorizer.transform(test_texts)

            for model_name, model in get_models(seed).items():
                print(f"  Training {model_name}")
                model.fit(X_train, y_train)
                predictions = model.predict(X_test)

                metrics = classification_metrics(y_test, predictions)
                rows.append({
                    "seed": seed,
                    "representation": representation,
                    "model": model_name,
                    **metrics
                })

                if seed == SEEDS[0]:
                    safe_name = f"{representation}_{model_name}".lower()
                    save_confusion_matrix(
                        y_test,
                        predictions,
                        f"confusion_{safe_name}.png",
                        f"{representation.upper()} - {model_name}"
                    )

                if (
                    seed == SEEDS[0]
                    and representation == "tfidf"
                    and model_name == "LogisticRegression"
                ):
                    import joblib
                    joblib.dump(vectorizer, ARTIFACTS / "tfidf_vectorizer.joblib")
                    joblib.dump(model, ARTIFACTS / "sentiment_model.joblib")

                    pd.DataFrame({
                        "text": test_texts,
                        "true": y_test.to_numpy(),
                        "predicted": predictions
                    }).to_csv(
                        TABLES / "test_predictions.csv",
                        index=False
                    )
                    saved_predictions = True

        print("Training Word2Vec...")
        w2v = train_word2vec(train_texts, seed=seed)
        W_train = average_vectors(train_texts, w2v)
        W_test = average_vectors(test_texts, w2v)

        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        w2v_model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1500,
                class_weight="balanced",
                random_state=seed
            )
        )
        w2v_model.fit(W_train, y_train)
        w2v_predictions = w2v_model.predict(W_test)

        rows.append({
            "seed": seed,
            "representation": "Word2Vec-average",
            "model": "LogisticRegression",
            **classification_metrics(y_test, w2v_predictions)
        })

        if seed == SEEDS[0]:
            w2v.save(str(ARTIFACTS / "word2vec.model"))
            neighbors = []
            for word in w2v.wv.index_to_key[:10]:
                similar_words = w2v.wv.most_similar(word, topn=5)
                neighbors.append({
                    "word": word,
                    "neighbors": ", ".join(w for w, _ in similar_words)
                })
            pd.DataFrame(neighbors).to_csv(
                TABLES / "word2vec_neighbors.csv",
                index=False
            )

    if not saved_predictions:
        raise RuntimeError("The TF-IDF Logistic Regression predictions were not saved.")

    results = pd.DataFrame(rows)
    results.to_csv(TABLES / "all_seed_results.csv", index=False)

    metric_columns = [
        "accuracy",
        "macro_f1",
        "negative_precision",
        "negative_recall",
        "negative_f1",
        "positive_precision",
        "positive_recall",
        "positive_f1"
    ]

    summary = results.groupby(
        ["representation", "model"]
    )[metric_columns].agg(["mean", "std"]).round(4)

    summary.to_csv(TABLES / "main_results_mean_std.csv")

    plot_data = (
        results.groupby(["representation", "model"])["macro_f1"]
        .agg(["mean", "std"])
        .reset_index()
    )
    plot_data["label"] = (
        plot_data["representation"] + "\n" + plot_data["model"]
    )

    plt.figure(figsize=(12, 6))
    plt.bar(
        plot_data["label"],
        plot_data["mean"],
        yerr=plot_data["std"].fillna(0),
        capsize=4
    )
    plt.ylabel("Macro-F1")
    plt.title("Classification Comparison: Mean Macro-F1 across Seeds")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES / "classification_macro_f1_comparison.png", dpi=200)
    plt.close()

    return results


def run_hyperparameter_study(df):
    print("\nRunning hyperparameter study...")
    train, val, _ = split_data(df, seed=42)

    vectorizer, X_train = fit_sparse(
        train["Text"].astype(str).tolist(),
        "tfidf",
        max_features=MAX_FEATURES
    )
    X_val = vectorizer.transform(val["Text"].astype(str).tolist())

    rows = []
    for c_value in [0.1, 1, 5, 10]:
        model = LogisticRegression(
            C=c_value,
            max_iter=1500,
            class_weight="balanced",
            random_state=42
        )
        model.fit(X_train, train["sentiment"])
        predictions = model.predict(X_val)

        rows.append({
            "C": c_value,
            "validation_macro_f1": f1_score(
                val["sentiment"],
                predictions,
                average="macro"
            )
        })

    pd.DataFrame(rows).to_csv(
        TABLES / "hyperparameter_study.csv",
        index=False
    )


def run_ablation_study(df):
    print("\nRunning ablation study...")
    train, val, _ = split_data(df, seed=42)

    train_texts = train["Text"].astype(str).tolist()
    val_texts = val["Text"].astype(str).tolist()
    y_train = train["sentiment"]
    y_val = val["sentiment"]

    experiments = [
        ("unigram_only", (1, 1), False, False),
        ("unigram_bigram", (1, 2), False, False),
        ("without_stopwords", (1, 2), True, False),
        ("with_lemmatization", (1, 2), False, True),
        ("stopwords_and_lemmatization", (1, 2), True, True)
    ]

    rows = []

    for name, ngrams, remove_stops, use_lemma in experiments:
        print(f"  Ablation: {name}")

        vectorizer = TfidfVectorizer(
            preprocessor=lambda text: clean_text(
                text,
                remove_stopwords=remove_stops,
                lemmatize=use_lemma
            ),
            tokenizer=str.split,
            token_pattern=None,
            lowercase=False,
            ngram_range=ngrams,
            max_features=MAX_FEATURES,
            min_df=2,
            sublinear_tf=True
        )

        X_train = vectorizer.fit_transform(train_texts)
        X_val = vectorizer.transform(val_texts)

        model = LogisticRegression(
            max_iter=1500,
            class_weight="balanced",
            random_state=42
        )
        model.fit(X_train, y_train)
        predictions = model.predict(X_val)

        rows.append({
            "ablation": name,
            "ngram_range": str(ngrams),
            "remove_stopwords": remove_stops,
            "lemmatization": use_lemma,
            "validation_macro_f1": f1_score(
                y_val,
                predictions,
                average="macro"
            )
        })

    pd.DataFrame(rows).to_csv(
        TABLES / "ablation_results.csv",
        index=False
    )


def run_summarization_evaluation(df, sample_size=300):
    print("\nRunning summarization evaluation...")

    _, _, test = split_data(df, seed=42)
    sample = test[test["Summary"].astype(str).str.strip().ne("")]

    sample = sample.sample(
        n=min(sample_size, len(sample)),
        random_state=42
    )

    methods = ["first", "luhn", "tfidf"]
    summary_rows = []
    human_rows = []

    for method in methods:
        predictions = []

        for text in sample["Text"]:
            if method == "first":
                prediction = " ".join(split_sentences(text)[:3])
            else:
                prediction = extractive_summary(text, method, 3)

            predictions.append(prediction)

        scores = rouge_scores(
            predictions,
            sample["Summary"].astype(str).tolist()
        )

        summary_rows.append({
            "method": method,
            **scores,
            "n": len(predictions)
        })

        if method == "tfidf":
            for (_, row), prediction in zip(sample.iterrows(), predictions):
                human_rows.append({
                    "review_text": row["Text"],
                    "reference_summary": row["Summary"],
                    "generated_summary": prediction,
                    "relevance_1_to_5": "",
                    "coverage_1_to_5": "",
                    "fluency_1_to_5": "",
                    "human_comments": ""
                })

    pd.DataFrame(summary_rows).to_csv(
        TABLES / "summarization_rouge.csv",
        index=False
    )

    pd.DataFrame(human_rows).head(30).to_csv(
        TABLES / "human_evaluation_worksheet.csv",
        index=False
    )


def run_similarity_experiment(df, sample_queries=30, candidate_count=100):
    print("\nRunning similarity experiment...")

    train, _, test = split_data(df, seed=42)

    vectorizer, X_train = fit_sparse(
        train["Text"].astype(str).tolist(),
        "tfidf",
        max_features=MAX_FEATURES
    )

    rng = np.random.default_rng(42)
    candidate_count = min(candidate_count, len(train))
    candidate_indices = rng.choice(
        len(train),
        size=candidate_count,
        replace=False
    )

    candidate_texts = train.iloc[candidate_indices]["Text"].astype(str).tolist()
    candidate_labels = train.iloc[candidate_indices]["sentiment"].tolist()
    candidate_vectors = X_train[candidate_indices]

    query_sample = test.sample(
        n=min(sample_queries, len(test)),
        random_state=42
    )

    rows = []

    for query_index, query_row in query_sample.iterrows():
        query_text = str(query_row["Text"])
        query_label = query_row["sentiment"]
        query_vector = vectorizer.transform([query_text])

        cosine_scores = []
        jaccard_scores = []

        for i in range(candidate_count):
            candidate_vector = candidate_vectors[i]
            cosine_score = manual_cosine(
                query_vector.toarray().ravel(),
                candidate_vector.toarray().ravel()
            )
            jaccard_score = jaccard_similarity(
                query_text,
                candidate_texts[i]
            )
            cosine_scores.append(cosine_score)
            jaccard_scores.append(jaccard_score)

        for method, scores in [
            ("manual_cosine", cosine_scores),
            ("jaccard", jaccard_scores)
        ]:
            top_indices = np.argsort(scores)[::-1][:5]
            relevant = 0

            for rank, idx in enumerate(top_indices, start=1):
                same_sentiment = candidate_labels[idx] == query_label
                relevant += int(same_sentiment)

                rows.append({
                    "query_text": query_text,
                    "query_sentiment": query_label,
                    "method": method,
                    "rank": rank,
                    "similarity_score": float(scores[idx]),
                    "retrieved_text": candidate_texts[idx],
                    "retrieved_sentiment": candidate_labels[idx],
                    "same_sentiment": same_sentiment
                })

    details = pd.DataFrame(rows)
    details.to_csv(TABLES / "similarity_examples.csv", index=False)

    precision = (
        details.groupby(["method", "query_text"])["same_sentiment"]
        .mean()
        .groupby("method")
        .agg(["mean", "std"])
        .reset_index()
        .rename(columns={
            "mean": "mean_precision_at_5",
            "std": "std_precision_at_5"
        })
    )

    precision.to_csv(
        TABLES / "similarity_evaluation.csv",
        index=False
    )


def run_error_analysis(n=100):
    prediction_path = TABLES / "test_predictions.csv"

    if not prediction_path.exists():
        raise FileNotFoundError(
            "Run classification experiments before error analysis."
        )

    predictions = pd.read_csv(prediction_path)
    wrong = predictions[
        predictions["true"] != predictions["predicted"]
    ].copy()

    wrong = wrong.sample(
        n=min(n, len(wrong)),
        random_state=42
    ) if len(wrong) else wrong

    wrong["error_type"] = ""
    wrong["analysis_notes"] = ""

    wrong.to_csv(
        TABLES / "error_analysis_examples.csv",
        index=False
    )

    return wrong


def run_experiments(max_rows=None):
    make_folders()

    print("Loading and preparing dataset...")
    df = load_reviews(max_rows=max_rows)

    if df.empty:
        raise ValueError("The loaded dataset is empty.")

    save_dataset_profile(df)

    print("Dataset size:", len(df))
    print("Class distribution:", df["sentiment"].value_counts().to_dict())

    classification_results = run_classification_experiments(df)
    run_hyperparameter_study(df)
    run_ablation_study(df)
    run_summarization_evaluation(df)
    run_similarity_experiment(df)

    error_examples = run_error_analysis()

    run_summary = {
        "dataset_rows": len(df),
        "seeds": SEEDS,
        "classification_experiments": len(classification_results),
        "error_examples_saved": len(error_examples),
        "outputs_directory": str(TABLES),
        "figures_directory": str(FIGURES),
        "artifacts_directory": str(ARTIFACTS)
    }

    with open(TABLES / "run_summary.json", "w", encoding="utf-8") as file:
        json.dump(run_summary, file, indent=4)

    print("\nALL EXPERIMENTS COMPLETED.")
    print(json.dumps(run_summary, indent=4))

    return classification_results
