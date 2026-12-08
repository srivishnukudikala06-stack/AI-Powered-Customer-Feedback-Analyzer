import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow import keras

st.set_page_config(page_title="AI Customer Feedback Analyzer", page_icon="📊", layout="wide")

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

@st.cache_resource
def load_artifacts():
    sentiment_model = joblib.load('models/sentiment_pipeline.pkl')
    complaint_model = joblib.load('models/complaint_model.pkl')
    priority_model = keras.models.load_model('models/priority_ann.keras')
    priority_preprocessor = joblib.load('models/priority_preprocessor.pkl')
    priority_encoder = joblib.load('models/priority_label_encoder.pkl')
    return sentiment_model, complaint_model, priority_model, priority_preprocessor, priority_encoder

sentiment_model, complaint_model, priority_model, priority_preprocessor, priority_encoder = load_artifacts()

st.title("CUSTOMER FEEDBACK ANALYZER")
st.write("Enter a customer review or complaint to predict **Sentiment**, **Complaint Type**, and **Priority**.")

# Optional customer details (used by the Priority ANN along with text)
with st.sidebar:
    st.header("Optional Order Details")
    st.caption("Used along with feedback text for Priority ANN prediction.")
    channel = st.selectbox("Channel", ["Website", "Mobile App", "Email", "Phone", "In-Store"])
    customer_type = st.selectbox("Customer Type", ["Returning", "New", "Loyal"])
    order_value = st.number_input("Order Value ($)", min_value=1.0, max_value=2000.0, value=55.0)
    days_as_customer = st.number_input("Days as Customer", min_value=1, max_value=3000, value=365)

sample_text = (
    "The product arrived two days late and the package was badly damaged. "
    "I also had difficulty getting support to respond."
)

feedback = st.text_area(
    "Enter customer feedback:",
    value="",
    placeholder=sample_text,
    height=130
)

if st.button("ANALYZE", type="primary", use_container_width=True):
    if not feedback.strip():
        st.warning("Please enter some customer feedback first.")
    else:
        cleaned = clean_text(feedback)

        # 1. Sentiment Prediction (Tuned Logistic Regression + TF-IDF)
        sent_pred = sentiment_model.predict([cleaned])[0]
        sent_conf = float(np.max(sentiment_model.predict_proba([cleaned])) * 100)

        # 2. Complaint Type Prediction (Logistic Regression + TF-IDF)
        comp_pred = complaint_model.predict([cleaned])[0]
        comp_conf = float(np.max(complaint_model.predict_proba([cleaned])) * 100)

        # 3. Priority Prediction (Keras ANN)
        input_df = pd.DataFrame([{
            'clean_text': cleaned,
            'order_value': order_value,
            'days_as_customer': days_as_customer,
            'channel': channel,
            'customer_type': customer_type
        }])
        X_proc = priority_preprocessor.transform(input_df)
        if hasattr(X_proc, "toarray"):
            X_proc = X_proc.toarray()
        X_proc = X_proc.astype('float32')

        prio_probs = priority_model.predict(X_proc, verbose=0)[0]
        prio_idx = int(np.argmax(prio_probs))
        prio_pred = priority_encoder.inverse_transform([prio_idx])[0]
        prio_conf = float(prio_probs[prio_idx] * 100)

        st.divider()
        st.subheader("Analysis Results")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Sentiment", sent_pred, f"{sent_conf:.1f}% confidence")
        with col2:
            st.metric("Complaint Type", comp_pred, f"{comp_conf:.1f}% confidence")
        with col3:
            st.metric("Priority", prio_pred, f"{prio_conf:.1f}% confidence")