BETH Preprocessing & Deep Learning Pipeline (Updated)
======================================================

Key fixes implemented to raise detection performance above the original ~0.16 baseline:
1. preprocessor.py
   - Streams CSV/CSV.GZ to valid standardized JSON with low RAM usage.
   - Safe signed integer parsing (preserves negative Linux syscall returns like -1, -13).
   - Safe args parsing (always list of dicts; never crashes TF-IDF on malformed rows).
   - CLI support (--all for train/val/test at once).

2. TF-IDF.py
   - Strips hex memory addresses (0x7ffc...), UUIDs, hashes, and bare numbers from TF-IDF.
   - Adds 14 domain-engineered numerical features (signed log returnValue, error flag,
     root/system UID, non-default mount namespace, stack depth, sensitive paths, log delta_t, etc.).
   - Uses RobustScaler + clipping + float32 (halves RAM/disk).
   - Persists vectorizer, scaler, and feature metadata to Vectorized_tfidf/artifacts/ for live SOAR inference.

3. event_profiler.py
   - Fits MiniBatchKMeans on TRAINING data ONLY, saves kmeans_profiler.joblib, and predicts val/test (no leakage).

4. data_prepare.py
   - Sorts chronologically ONCE so FNN, CNN, LSTM, and Autoencoder are 100% aligned.
   - Writes float32 sliding windows in vectorized chunks via open_memmap (hardlinks CNN/LSTM to save disk).
   - Supports --target evil | sus | sus_or_evil while preserving evil ground-truth arrays.
   - Writes DL_Data/meta.json with align_offset for exact ensemble alignment.

5. Model_Training/
   - Upgraded FNN (BatchNorm + Dropout), 1D-CNN (dual GlobalMax/AvgPooling), BiLSTM, and new benign-only Autoencoder (essential for BETH OOD test split).
   - Focal loss / balanced class weights + ReduceLROnPlateau + EarlyStopping.
   - Full security metrics (Precision, Recall, F1, ROC-AUC, PR-AUC, FPR, Confusion Matrix) + validation-tuned thresholds.
   - Fixed ensemble_models.py with exact row alignment (FNN[align_offset:]) and PR-AUC weight optimization.

Recommended Run Order (after downloading BETH CSVs into Preprocessing/archive/)
-------------------------------------------------------------------------------
1. python Preprocessing/preprocessor.py --all
2. python Preprocessing/TF-IDF.py --max-features 300
3. python Preprocessing/event_profiler.py --n-clusters 5
4. python Preprocessing/data_prepare.py --seq-len 10 --target sus_or_evil --include-profile
   (or --target evil to train strictly on evil labels)
5. python Preprocessing/Model_Training/train_autoencoder.py
6. python Preprocessing/Model_Training/train_fnn.py --loss focal
7. python Preprocessing/Model_Training/train_cnn.py --loss focal
8. python Preprocessing/Model_Training/train_lstm.py --loss focal
9. python Preprocessing/Model_Training/ensemble_models.py
10. python Preprocessing/Model_Training/evaluation.py

Note: For TensorFlow compatibility on Windows, Python 3.11 or 3.12 virtualenv is recommended.
