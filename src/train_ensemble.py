import os, argparse, joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from preproc_shared import preproc_for_tfidf, map_score_to_label

def build_features(args):
    word = TfidfVectorizer(
        preprocessor=preproc_for_tfidf,
        ngram_range=(1, args.ngram_max),
        min_df=args.min_df,
        max_df=args.max_df,
        sublinear_tf=True,
    )
    if args.char_ngrams:
        char = TfidfVectorizer(
            preprocessor=preproc_for_tfidf,
            analyzer=args.char_analyzer,
            ngram_range=(args.char_min_n, args.char_max_n),
            min_df=max(2, args.min_df),
            max_df=args.max_df,
        )
        return FeatureUnion([("word", word), ("char", char)])
    return word

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/raw/all_apps_merged.csv")
    p.add_argument("--out", default="models/ensemble_soft.joblib")

    # fitur
    p.add_argument("--min_df", type=int, default=2)
    p.add_argument("--max_df", type=float, default=0.99)
    p.add_argument("--ngram_max", type=int, default=3)
    p.add_argument("--char_ngrams", action="store_true")
    p.add_argument("--char_analyzer", choices=["char","char_wb"], default="char_wb")
    p.add_argument("--char_min_n", type=int, default=3)
    p.add_argument("--char_max_n", type=int, default=5)

    # data split
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--random_state", type=int, default=42)

    # hyper model
    p.add_argument("--C_lr", type=float, default=3.0)
    p.add_argument("--C_svm", type=float, default=2.0)
    p.add_argument("--alpha", type=float, default=0.5)  # CNB smoothing
    # voting weights (boleh diutak-atik)
    p.add_argument("--w_lr", type=float, default=2.0)
    p.add_argument("--w_svm", type=float, default=2.0)
    p.add_argument("--w_cnb", type=float, default=1.0)

    args = p.parse_args()
    os.makedirs("models", exist_ok=True)

    # load & label
    df = pd.read_csv(args.input)
    df = df.dropna(subset=["content","score"]).copy()
    df["label"] = df["score"].apply(map_score_to_label)
    df = df[df["content"].astype(str).str.len() >= 5]

    X, y = df["content"], df["label"]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )

    feats = build_features(args)

    # base models
    lr  = LogisticRegression(C=args.C_lr, solver="liblinear", max_iter=2000)
    svm = CalibratedClassifierCV(LinearSVC(C=args.C_svm), method="sigmoid", cv=3)
    cnb = ComplementNB(alpha=args.alpha)

    # voting (soft)
    from sklearn.ensemble import VotingClassifier
    vote = VotingClassifier(
        estimators=[("lr", lr), ("svm", svm), ("cnb", cnb)],
        voting="soft",
        weights=[args.w_lr, args.w_svm, args.w_cnb]
    )

    pipe = Pipeline([
        ("feats", feats),   # TF-IDF gabungan (word + char_wb)
        ("vote", vote),
    ])

    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)

    acc = accuracy_score(yte, pred)
    print(f"Soft Voting (LR/SVM/CNB) | Acc: {acc:.4f}")
    print(classification_report(yte, pred, digits=4))
    print("Confusion Matrix:\n", confusion_matrix(yte, pred))

    joblib.dump(pipe, args.out)
    print(f"\nModel saved -> {args.out}")

if __name__ == "__main__":
    main()
