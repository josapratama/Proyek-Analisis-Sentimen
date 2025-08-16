import argparse, joblib, os, sys
# Penting: import modul preprocessing agar pickle bisa resolve referensi
import preproc_shared  # noqa: F401  (hanya untuk memastikan modul ter-load)

def predict_texts(texts, model_path):
    if not os.path.exists(model_path):
        print(f"Model not found at: {model_path}\nHint: latih dulu modelnya.")
        sys.exit(1)
    pipe = joblib.load(model_path)
    return pipe.predict(texts)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", nargs="+", required=True, help="Kalimat untuk diprediksi")
    parser.add_argument("--model_path", default="models/tfidf_linear.joblib")
    
    args = parser.parse_args()

    labels = predict_texts(args.text, args.model_path)
    for t, l in zip(args.text, labels):
        print(f"[{l}] {t}")
