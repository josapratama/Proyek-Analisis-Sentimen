import os, argparse, joblib
import pandas as pd
from sklearn.utils import resample
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from preproc_shared import preproc_for_tfidf, map_score_to_label
from sklearn.naive_bayes import ComplementNB

def build_features(args):
    """Bangun fitur: word TF-IDF (+opsional char TF-IDF)."""
    word = TfidfVectorizer(
        preprocessor=preproc_for_tfidf,
        ngram_range=(1, args.ngram_max),
        min_df=args.min_df,
        max_df=args.max_df,
        sublinear_tf=True
    )
    if args.char_ngrams:
        char = TfidfVectorizer(
            preprocessor=preproc_for_tfidf,
            analyzer=args.char_analyzer,
            ngram_range=(args.char_min_n, args.char_max_n),
            min_df=max(2, args.min_df),
            max_df=args.max_df
        )
        return FeatureUnion([("word", word), ("char", char)])
    return word

def build_classifier(args):
    class_weight = None if args.no_balanced else "balanced"
    if args.model == "svm":
        return LinearSVC(C=args.C, class_weight=class_weight)
    if args.model == "logreg":
        # Hilangkan FutureWarning: jangan set multi_class eksplisit
        return LogisticRegression(
            C=args.C,
            class_weight=class_weight,
            solver="liblinear",
            max_iter=2000,
        )
    # Complement Naive Bayes (sering bagus untuk teks)
    return ComplementNB(alpha=args.alpha)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/raw/all_apps_merged.csv",
                   help="CSV hasil scraping (punya kolom 'content' & 'score')")
    p.add_argument("--out", default="models/tfidf_linear.joblib",
                   help="Path penyimpanan model")
    p.add_argument("--char_analyzer", choices=["char","char_wb"], default="char",
               help="Analyzer untuk fitur karakter")
    p.add_argument("--model", choices=["svm","logreg","cnb"], default="svm",
               help="Pilih algoritma linear / CNB")
    p.add_argument("--alpha", type=float, default=1.0,
               help="Smoothing untuk ComplementNB (abaikan untuk model lain)")
    p.add_argument("--class_prior", nargs="+", type=float, default=None,
               help="Prior kelas untuk ComplementNB (abaikan untuk model lain)")
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--C", type=float, default=2.0)
    p.add_argument("--min_df", type=int, default=2)
    p.add_argument("--max_df", type=float, default=0.98)
    p.add_argument("--ngram_max", type=int, default=3)
    p.add_argument("--oversample", action="store_true",
                   help="Oversampling kelas minoritas di data latih")
    p.add_argument("--no_balanced", action="store_true",
                   help="Matikan class_weight='balanced'")
    p.add_argument("--char_ngrams", action="store_true",
                   help="Tambah fitur char n-grams (mis. 3–5)")
    p.add_argument("--char_min_n", type=int, default=3)
    p.add_argument("--char_max_n", type=int, default=5)
    p.add_argument("--random_state", type=int, default=42)
    args = p.parse_args()

    os.makedirs("models", exist_ok=True)

    # Load & label
    df = pd.read_csv(args.input)
    df = df.dropna(subset=["content","score"]).copy()
    df["label"] = df["score"].apply(map_score_to_label)
    df = df[df["content"].astype(str).str.len() >= 5]
    df = df[df["content"].astype(str).str.split().str.len() >= 3]

    X, y = df["content"], df["label"]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )

    # Oversample (train only)
    if args.oversample:
        tr = pd.DataFrame({"text": Xtr, "label": ytr})
        target_n = tr["label"].value_counts().max()
        tr_bal = pd.concat([
            resample(g, replace=True, n_samples=target_n, random_state=args.random_state)
            for _, g in tr.groupby("label")
        ])
        tr_bal = tr_bal.sample(frac=1.0, random_state=args.random_state).reset_index(drop=True)
        Xtr, ytr = tr_bal["text"], tr_bal["label"]
        print("Oversampling ON")
        print("Distribusi label (train) setelah oversample:")
        print(ytr.value_counts())

    feats = build_features(args)
    clf   = build_classifier(args)

    pipe = Pipeline([
        ("feats", feats),
        ("clf",   clf)
    ])

    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)

    acc = accuracy_score(yte, pred)
    print(f"\nModel: {args.model.upper()} | CharNgrams: {args.char_ngrams} | "
          f"Oversample: {args.oversample} | Balanced: {not args.no_balanced}")
    print(f"Test Accuracy: {acc:.4f}")
    print(classification_report(yte, pred, digits=4))
    print("Confusion Matrix:\n", confusion_matrix(yte, pred))

    joblib.dump(pipe, args.out)
    print(f"\nModel saved -> {args.out}")

if __name__ == "__main__":
    main()
