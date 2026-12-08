# Model Evaluation Report — AI-Powered Customer Feedback Analyzer

## 1. Overview
This report compares the performance of traditional Machine Learning (NLP) models and a Deep Learning (Keras ANN) model trained on the 30,000-row customer feedback dataset across three supervised classification tasks:
1. **Sentiment Analysis** (`Positive`, `Neutral`, `Negative`)
2. **Complaint Type Classification** (8 categories)
3. **Priority Prediction** (`Low`, `Medium`, `High`)

All tasks used an **80/20 stratified train-test split** (24,000 training samples, 6,000 test samples).

---

## 2. Model Comparison & Metrics

| Task | Model | Features Used | Tuning / Validation | Accuracy | Weighted F1 |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Sentiment Analysis** | Multinomial Naive Bayes (Baseline) | TF-IDF (5,000 features) | 80/20 Stratified Split | 100.0% | 1.00 |
| **Sentiment Analysis** | Tuned Logistic Regression | TF-IDF (unigrams + bigrams) | 3-Fold GridSearchCV (`C`, `ngram_range`) | 100.0% | 1.00 |
| **Complaint Classification** | Logistic Regression | TF-IDF (unigrams + bigrams) | 5-Fold Cross-Validation | 100.0% | 1.00 |
| **Priority Prediction** | Logistic Regression (Baseline) | TF-IDF + StandardScaler + OneHotEncoder | 80/20 Stratified Split | 48.4% | ~0.48 |
| **Priority Prediction** | Keras Feed-Forward ANN | TF-IDF + StandardScaler + OneHotEncoder | 20% Validation Split + EarlyStopping | ~48.5% | ~0.48 |

---

## 3. Confusion Matrix & Per-Task Observations

### A. Sentiment & Complaint Type (NLP Tasks)
- Both Sentiment Analysis and Complaint Type Classification achieved **1.00 precision, recall, and F1-score** across all classes.
- The confusion matrices show zero misclassifications on the test set because the feedback texts contain distinct, well-structured phrases for each sentiment polarity and complaint category.
- **Model choice:** Logistic Regression with TF-IDF was selected and serialized (`sentiment_pipeline.pkl`, `complaint_model.pkl`) as it handles high-dimensional sparse text features efficiently and provides calibrated confidence probabilities.

### B. Priority Prediction (Baseline ML vs Keras ANN)
- **Architecture:** Feed-Forward ANN (`Input -> Dense(128, ReLU) -> Dropout(0.3) -> Dense(64, ReLU) -> Dropout(0.2) -> Dense(3, Softmax)`), compiled with `adam` optimizer and `sparse_categorical_crossentropy` loss.
- **Performance:** Both the traditional Logistic Regression baseline (~48.4%) and the Keras ANN (~48.5%) outperformed a random 3-class baseline (33.3%) by ~15 percentage points.
- **Confusion Matrix Observation:** The ANN clearly separates **High** vs **Low** priority feedback (strongly correlated with Negative vs Positive sentiment), while **Medium** priority overlaps heavily with both High and Low cases in the dataset.
- **Overfitting Control:** Using `Dropout` layers and `EarlyStopping(patience=3, restore_best_weights=True)` stopped training automatically before validation loss degraded.

---

## 4. Key Takeaways
- A single dataset can power multiple supervised tasks simply by switching the target column and feature pipeline.
- Linear models with TF-IDF are fast and highly effective for structured text classification, whereas the Keras ANN integrates mixed inputs (TF-IDF + scaled numerical + one-hot categorical features) in a single neural network.
- All trained artifacts (`sentiment_pipeline.pkl`, `complaint_model.pkl`, `priority_ann.keras`, preprocessor, and label encoder) are serialized in `models/` for instant inference in the Streamlit app (`app.py`).
-
