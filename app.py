
import streamlit as st
import pandas as pd
from pathlib import Path
from train import load_data, build_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Spam Email Detection",
    page_icon="📧",
    layout="wide"
)

@st.cache_resource
def load_model():
    df = load_data(BASE / "emails.csv")
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"],
        test_size=0.2,
        stratify=df["label"],
        random_state=42
    )
    model = build_pipeline(
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    )
    model.fit(X_train, y_train)
    return model

model = load_model()

st.title("📧 Spam Email Detection System")
st.subheader("Machine Learning Based Email Classification")

st.sidebar.title("Project Information")
st.sidebar.write("Name: Shivraj Mahadev Pujari")
st.sidebar.write("Roll No: AD3303")
st.sidebar.write("Department: AI & DS")
st.sidebar.write("Subject: RCA")
st.sidebar.write("Algorithm: Logistic Regression")

tab1, tab2, tab3 = st.tabs([
    "Email Detection",
    "Model Performance",
    "About Project"
])

with tab1:
    st.header("Check Your Email")

    subject = st.text_input("Email Subject")
    message = st.text_area(
        "Email Content",
        height=220,
        placeholder="Enter your email message here..."
    )

    if st.button("Detect Spam", type="primary"):
        if not subject.strip() and not message.strip():
            st.warning("Please enter an email.")
        else:
            email = f"Subject: {subject}\n\n{message}"
            prediction = model.predict([email])[0]
            probability = model.predict_proba([email])[0][1]

            if prediction == 1:
                st.error("⚠️ SPAM EMAIL DETECTED")
            else:
                st.success("✅ HAM - NON-SPAM EMAIL")

            st.metric(
                "Spam Probability",
                f"{probability * 100:.2f}%"
            )
            st.progress(float(probability))

with tab2:
    st.header("Model Evaluation")

    st.caption("Previously recorded synthetic dataset results")

    results = pd.DataFrame({
        "Algorithm": [
            "Naive Bayes",
            "Logistic Regression",
            "Linear SVM"
        ],
        "Accuracy": ["99.60%", "100%", "100%"],
        "Precision": ["98.90%", "100%", "100%"],
        "Recall": ["100%", "100%", "100%"],
        "F1 Score": ["99.44%", "100%", "100%"]
    })

    st.dataframe(results, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Confusion Matrix")
        st.image(str(BASE / "confusion_matrix.webp"))

    with col2:
        st.subheader("Important Features")
        st.image(str(BASE / "top_features.webp"))

    st.info(
        "Results are based on synthetic email data "
        "and may differ on real-world emails."
    )

with tab3:
    st.header("About the Project")

    st.write(
        "This project uses Machine Learning and Natural "
        "Language Processing to classify emails as spam "
        "or ham. TF-IDF converts email text into numerical "
        "features, which are classified using Logistic Regression."
    )

    st.subheader("Technologies Used")
    st.write("Python, Streamlit, Scikit-learn, Pandas, NumPy, NLP")

st.divider()
st.caption("Developed by Shivraj Mahadev Pujari | RCA CIE Activity-6")
