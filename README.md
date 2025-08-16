# Proyek Analisis Sentimen (Google Play Reviews)

Proyek ini melakukan scraping ulasan aplikasi Google Play (ID), pembersihan teks, pelabelan sentimen (negatif / netral / positif), pelatihan model klasifikasi (Linear SVM, Logistic Regression, Complement Naive Bayes), serta ensemble soft voting. Disediakan juga skrip inference untuk uji cepat.

Akurasi terbaik yang diperoleh (run referensi): 85.43% pada test set menggunakan soft voting (LR + Calibrated SVM + CNB) dengan fitur TF-IDF (word + char_wb).

## Struktur

```tree
sentiment-project/
├─ data/
│  ├─ raw/                    # hasil scraping per app + all_apps_merged.csv
│  └─ processed/              # (opsional) dataset bersih untuk EDA/notebook
├─ models/                    # model tersimpan (.joblib / .h5 jika ada)
├─ notebooks/                 # (opsional) EDA & eksperimen (ipynb)
├─ src/
│  ├─ scrape_playstore.py     # scraping Google Play
│  ├─ preproc_shared.py       # fungsi preprocessing bersama (dipakai train & inference)
│  ├─ train_svm.py            # training SVM / Logistic Regression / CNB (TF-IDF)
│  ├─ train_ensemble.py       # training ensemble soft voting (LR + SVM + CNB)
│  └─ inference.py            # prediksi cepat dari model tersimpan
├─ requirements.txt
└─ README.md
```

## Persiapan

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install --upgrade pip
pip install -r requirements.txt
```

## Alur Cepat (Terminal)

1. Scrape (edit APPS di src/scrape_playstore.py):

   ```bash
   python src/scrape_playstore.py --per_app_target 4000
   ```

   Output gabungan akan tersimpan di:

   ```bash
   data/raw/all_apps_merged.csv
   ```

2. Latih model (opsi tunggal atau beberapa skema)

   - **2A. Baseline Linear (SVM / Logistic Regression / CNB)**

     Contoh Logistic Regression + word+char TF-IDF:

     ```bash
     python src/train_svm.py --model logreg --char_ngrams --no_balanced \
     --C 3.0 --min_df 1 --max_df 0.995 --ngram_max 3 \
     --out models/tfidf_logreg_wc.joblib
     ```

     Contoh **SVM**:

     ```bash
     python src/train_svm.py --model svm --char_ngrams --no_balanced \
     --C 4.0 --min_df 1 --max_df 0.995 --ngram_max 3 \
     --out models/tfidf_svm_wc_nobal.joblib
     ```

     Contoh **Complement Naive Bayes (CNB)**:

     ```bash
     python src/train_svm.py --model cnb --char_ngrams --char_analyzer char_wb \
     --alpha 0.5 --min_df 2 --max_df 0.99 --ngram_max 3 \
     --out models/tfidf_cnb_wb.joblib
     ```

   - **2B. Ensemble Soft Voting (Recommended) ✅**

     Konfigurasi yang menghasilkan **Acc ≈ 0.8543** (run referensi):

     ```bash
     python src/train_ensemble.py --char_ngrams \
     --char_analyzer char_wb \
     --min_df 2 --max_df 0.99 --ngram_max 3 \
     --C_lr 3.0 --C_svm 2.0 --alpha 0.4 \
     --w_lr 2 --w_svm 2 --w_cnb 1 \
     --out models/ensemble_soft.joblib
     ```

     Ringkasan metrik (contoh run):

     - **Accuracy**: 0.8543

     - **Confusion Matrix**:

     ```lua
     [[1532    0  185]
     [ 146    2   68]
     [ 247    0 2253]]
     ```

3. Inference (uji cepat)

```bash
python src/inference.py --model_path models/ensemble_soft.joblib \
  --text "Aplikasinya mantap, fitur lengkap" "Sering nge-lag dan error"
# [positif] Aplikasinya mantap, fitur lengkap
# [negatif] Sering nge-lag dan error
```

## (Opsional) Alur via Notebook

- notebooks/01_eda_labeling.ipynb: EDA (head/info/describe), histogram, korelasi, distribusi label; ekspor dataset_clean.csv ke data/processed/.

- notebooks/02_train_baselines.ipynb: eksperimen baseline (SVM/LogReg/CNB).

- notebooks/03_train_deeplearning.ipynb: eksperimen DL (mis. BiLSTM / IndoBERT) bila ingin menembus >90%.
