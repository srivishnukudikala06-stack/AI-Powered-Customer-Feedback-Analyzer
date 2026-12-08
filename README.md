# AI-Powered Customer Feedback Analyzer

An end-to-end Machine Learning, Natural Language Processing (NLP), and Deep Learning (Keras ANN) application that analyzes customer reviews/complaints and produces three predictions from a single feedback record:
1. **Sentiment** (`Positive`, `Neutral`, `Negative`)
2. **Complaint Type** (8 categories)
3. **Priority** (`Low`, `Medium`, `High`)

---

## Dataset Overview
- **File:** `data/customer_feedback.csv`
- **Size:** 30,000 records, 9 columns, 0 missing values
- **Features:** `feedback_text`, `channel`, `customer_type`, `order_value`, `days_as_customer`
- **Target Columns:**
  - `sentiment`: Negative (12,571), Positive (10,916), Neutral (6,513)
  - `complaint_type`: Product Quality, Delivery, Technical Issue, Customer Service, Returns & Refunds, Billing, Pricing, Packaging
  - `priority`: Low (10,200), Medium (9,900), High (9,900)

---

## Project Structure
```text
customer-feedback-analyzer/
├── data/
│   └── customer_feedback.csv
├── notebooks/
│   ├── data_analysis.ipynb
│   ├── nlp_models.ipynb
│   └── ann_model.ipynb
├── models/
│   ├── sentiment_pipeline.pkl
│   ├── complaint_model.pkl
│   ├── priority_ann.keras
│   ├── priority_preprocessor.pkl
│   └── priority_label_encoder.pkl
├── app.py
├── requirements.txt
├── EVALUATION_REPORT.md
└── README.md
