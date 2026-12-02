from io import StringIO
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


# --------------------------------------------------
# PAGE SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🎫",
    layout="centered",
)

EXPECTED_COUNTS = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30,
}


# --------------------------------------------------
# COLORS AND STYLING
# --------------------------------------------------

st.markdown(
    """
    <style>
        .stApp {
            background: #f3f6fc;
            color: #17243b;
        }

        .block-container {
            max-width: 960px;
            padding-top: 2.5rem;
            padding-bottom: 3rem;
        }

        h1, h2, h3 {
            color: #14243e !important;
            letter-spacing: -0.025em;
        }

        [data-testid="stMarkdownContainer"],
        [data-testid="stText"],
        [data-testid="stCaptionContainer"],
        [data-testid="stWidgetLabel"] {
            color: #334155;
        }

        .hero {
            background: linear-gradient(120deg, #14243e, #234a80);
            border-radius: 22px;
            padding: 30px;
            margin-bottom: 24px;
            box-shadow: 0 12px 30px rgba(20, 36, 62, 0.12);
        }

        .hero-label {
            color: #a9d8ff;
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 0.13em;
            margin-bottom: 10px;
        }

        .hero h1 {
            color: #ffffff !important;
            font-size: 44px;
            margin: 0;
            padding: 0;
        }

        .hero p {
            color: #e0eafa;
            font-size: 17px;
            line-height: 1.6;
            margin: 12px 0 0;
            max-width: 650px;
        }

        .category-tags {
            margin-top: 20px;
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }

        .category-tag {
            display: inline-block;
            background: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.2);
            color: #ffffff;
            border-radius: 100px;
            padding: 6px 13px;
            font-size: 13px;
        }

        [data-testid="stForm"] {
            background: #ffffff;
            border: 1px solid #dce4f0;
            border-radius: 18px;
            padding: 24px;
            box-shadow: 0 6px 20px rgba(20, 36, 62, 0.04);
        }

        [data-testid="stTextArea"] textarea {
            background: #f8faff !important;
            color: #17243b !important;
            font-size: 16px !important;
            line-height: 1.6;
            caret-color: #2563eb;
        }

        [data-testid="stTextArea"] textarea::placeholder {
            color: #64748b !important;
            opacity: 1;
        }

        [data-testid="stFormSubmitButton"] button {
            background: #2563eb !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 10px;
            min-height: 48px;
            font-weight: 600;
        }

        [data-testid="stFormSubmitButton"] button:hover {
            background: #1d4ed8 !important;
        }

        [data-testid="stFormSubmitButton"] button:focus-visible {
            outline: 3px solid #93c5fd;
            outline-offset: 3px;
        }

        [data-testid="stFormSubmitButton"] button p {
            color: #ffffff !important;
        }

        [data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #dce4f0;
            border-radius: 14px;
            padding: 18px;
        }

        [data-testid="stMetricLabel"],
        [data-testid="stMetricLabel"] p {
            color: #52627a !important;
        }

        [data-testid="stMetricValue"] {
            color: #173c75 !important;
        }

        .result-card {
            border-radius: 16px;
            padding: 24px;
            margin-top: 18px;
            border: 1px solid;
        }

        .result-label {
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 0.1em;
            margin-bottom: 8px;
        }

        .result-title {
            font-size: 30px;
            font-weight: 750;
            line-height: 1.25;
        }

        .result-description {
            margin-top: 8px;
            font-size: 15px;
            line-height: 1.6;
        }

        .example-card {
            background: #ffffff;
            border: 1px solid #dce4f0;
            border-top: 4px solid;
            border-radius: 12px;
            padding: 18px;
            margin-bottom: 12px;
        }

        .example-title {
            color: #17243b;
            font-weight: 700;
            margin-bottom: 8px;
        }

        .example-text {
            color: #52627a;
            font-size: 14px;
            line-height: 1.6;
        }

        .prototype-note {
            background: #e9eef7;
            color: #465773;
            border-radius: 12px;
            padding: 16px 18px;
            font-size: 13px;
            line-height: 1.7;
            margin-top: 28px;
        }

        @media (max-width: 640px) {
            .hero {
                padding: 22px;
            }

            .hero h1 {
                font-size: 34px;
            }

            [data-testid="stForm"] {
                padding: 16px;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# VALIDATE DATA, TRAIN MODEL, AND EVALUATE
# --------------------------------------------------

@st.cache_resource(show_spinner="Preparing your ticket sorter...")
def train_and_evaluate(csv_contents):
    try:
        data = pd.read_csv(
            StringIO(csv_contents),
            dtype=str,
            keep_default_na=False,
        )
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise ValueError(
            "Please check tickets.csv. It must be a correctly formatted "
            "CSV with the columns request and category."
        ) from error

    required_columns = ["request", "category"]

    if not all(column in data.columns for column in required_columns):
        raise ValueError(
            "tickets.csv must include columns named request and category."
        )

    data = data[required_columns].copy()

    if data.isna().any().any():
        raise ValueError(
            "Some requests or categories are missing. "
            "Please fill in every request and category in tickets.csv."
        )

    for column in required_columns:
        data[column] = data[column].str.strip()

    if data.eq("").any().any():
        raise ValueError(
            "Some requests or categories are blank. "
            "Please fill in every request and category in tickets.csv."
        )

    counts = data["category"].value_counts().to_dict()

    if len(data) != 90 or counts != EXPECTED_COUNTS:
        raise ValueError(
            "tickets.csv must contain exactly 90 requests: "
            "30 Technology, 30 Billing, and 30 Account Access. "
            "Use these exact category names."
        )

    train_requests, test_requests, train_categories, test_categories = (
        train_test_split(
            data["request"],
            data["category"],
            test_size=0.20,
            stratify=data["category"],
            random_state=42,
        )
    )

    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )

    model.fit(train_requests, train_categories)

    predictions = model.predict(test_requests)
    accuracy = accuracy_score(test_categories, predictions)

    return model, counts, accuracy, len(test_requests)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    """
    <div class="hero">
        <div class="hero-label">SMART SUPPORT • SIMPLE SORTING</div>
        <h1>HelpDesk AI</h1>
        <p>
            Turn a support request into a clear category.
            Describe the issue below and let AI suggest where it belongs.
        </p>
        <div class="category-tags">
            <span class="category-tag">Technology</span>
            <span class="category-tag">Billing</span>
            <span class="category-tag">Account Access</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# LOAD THE ORIGINAL CSV
# --------------------------------------------------

csv_path = Path(__file__).resolve().parent / "tickets.csv"

try:
    csv_contents = csv_path.read_text(encoding="utf-8-sig")
except FileNotFoundError:
    st.error(
        "Your dataset is missing. Save your original tickets.csv "
        "in the same folder as app.py, then reload the app."
    )
    st.stop()
except UnicodeError:
    st.error(
        "We could not read tickets.csv. "
        "Please save the original dataset using UTF-8 encoding."
    )
    st.stop()
except OSError:
    st.error(
        "We could not open tickets.csv. "
        "Check that the file is readable and is in the same folder as app.py."
    )
    st.stop()

try:
    model, counts, accuracy, test_count = train_and_evaluate(csv_contents)
except ValueError as error:
    st.error(str(error))
    st.stop()


# --------------------------------------------------
# REQUEST FORM
# --------------------------------------------------

with st.form("request_form"):
    st.subheader("Classify a support request")
    st.write("Describe one issue at a time for the clearest result.")

    request_text = st.text_area(
        "What do you need help with?",
        height=170,
        placeholder="Example: My laptop freezes when I open a document.",
    )

    submitted = st.form_submit_button(
        "Classify Request",
        type="primary",
        use_container_width=True,
    )

if submitted:
    cleaned_request = request_text.strip()

    if not cleaned_request:
        st.info("Please enter a support request, then click Classify Request.")
    else:
        predicted_category = model.predict([cleaned_request])[0]

        category_styles = {
            "Technology": {
                "background": "#eff6ff",
                "border": "#bfdbfe",
                "color": "#1e40af",
                "description": "Computer problems, crashes, and slow devices.",
            },
            "Billing": {
                "background": "#ecfdf5",
                "border": "#a7f3d0",
                "color": "#065f46",
                "description": "Charges, invoices, payments, and refunds.",
            },
            "Account Access": {
                "background": "#f5f3ff",
                "border": "#ddd6fe",
                "color": "#5b21b6",
                "description": "Passwords, signing in, and account recovery.",
            },
        }

        style = category_styles[predicted_category]

        # Only fixed category labels and descriptions enter this HTML.
        # The user's request is never inserted into HTML.
        st.markdown(
            f"""
            <div class="result-card"
                 style="background: {style['background']};
                        border-color: {style['border']};
                        color: {style['color']};"
                 role="status">
                <div class="result-label">PREDICTED CATEGORY</div>
                <div class="result-title">{predicted_category}</div>
                <div class="result-description">
                    {style['description']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.caption(
    "Requests are processed in memory. This app does not save your requests "
    "or send them to external services."
)


# --------------------------------------------------
# EXAMPLE REQUESTS
# --------------------------------------------------

st.markdown("")
st.subheader("Need an example?")
st.write("Copy one of these requests into the box above.")

examples = [
    (
        "Technology",
        "My laptop freezes when I open a document.",
        "#2563eb",
    ),
    (
        "Billing",
        "I was charged twice for my subscription.",
        "#059669",
    ),
    (
        "Account Access",
        "I forgot my password and cannot sign in.",
        "#7c3aed",
    ),
]

example_columns = st.columns(3)

for column, (category, example, color) in zip(example_columns, examples):
    with column:
        st.markdown(
            f"""
            <div class="example-card" style="border-top-color: {color};">
                <div class="example-title">{category}</div>
                <div class="example-text">{example}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# --------------------------------------------------
# DATASET AND EVALUATION
# --------------------------------------------------

st.divider()
st.subheader("Dataset and performance")
st.write("The model learns from your original 90 fictional support requests.")

dataset_columns = st.columns(3)

for column, category in zip(dataset_columns, EXPECTED_COUNTS):
    column.metric(category, counts[category])

st.markdown("")

accuracy_column, test_column = st.columns(2)
accuracy_column.metric("Test accuracy", f"{accuracy:.1%}")
test_column.metric("Test examples", test_count)

st.caption("Training: 72 requests • Testing: 18 requests")

st.write(
    "Test accuracy is the percentage of fictional test requests the model "
    "categorized correctly. It measures performance on fictional test data, "
    "not confidence in an individual prediction."
)


# --------------------------------------------------
# HOW IT WORKS
# --------------------------------------------------

st.divider()
st.subheader("How It Works")

st.markdown(
    """
    1. **Load the examples.** The app checks your original tickets.csv dataset.
    2. **Split the data.** It uses 80% for training and 20% for testing,
       keeping the categories balanced.
    3. **Learn patterns.** TF-IDF converts text into numerical features.
       Logistic Regression learns from the training requests only.
    4. **Check performance.** The model predicts categories for the
       test requests, which were not used for training.
    5. **Sort your request.** The trained model suggests one of the
       three categories.
    """
)

st.markdown(
    """
    <div class="prototype-note">
        Classroom prototype trained on fictional examples.
        Predictions may be incorrect.
        Unrelated requests may still receive a category.
    </div>
    """,
    unsafe_allow_html=True,
)