import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Iris Flower Classification",
    page_icon="🌸",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

.main {
    background-color: #0E1117;
    color: white;
}

h1, h2, h3 {
    color: #00F5FF;
}

.stButton>button {
    background-color: #00F5FF;
    color: black;
    border-radius: 10px;
    border: none;
    padding: 10px 20px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------

st.title("🌸 Iris Flower Classification")

st.markdown("---")

# ---------------- LOAD DATA ----------------

data = load_iris()

X = data.data
y = data.target

features = data.feature_names

df = pd.DataFrame(X, columns=features)

df['target'] = y

df['flower_name'] = df['target'].apply(
    lambda x: data.target_names[x]
)

# ---------------- DATA PREVIEW ----------------

st.subheader("📊 Dataset Preview")

st.dataframe(df.head())

# ---------------- SIDE BY SIDE VISUALIZATION ----------------

st.subheader("📈 Data Visualization")

col1, col2 = st.columns(2)

# -------- SCATTER PLOT --------

with col1:

    fig1, ax1 = plt.subplots(figsize=(4,3))

    scatter = ax1.scatter(
        df['sepal length (cm)'],
        df['petal length (cm)'],
        c=df['target'],
        alpha=0.7
    )

    ax1.set_xlabel("Sepal Length")

    ax1.set_ylabel("Petal Length")

    ax1.set_title("Sepal vs Petal")

    st.pyplot(fig1)

# -------- HISTOGRAM --------

with col2:

    selected_feature = st.selectbox(
        "Select Feature",
        features
    )

    fig2, ax2 = plt.subplots(figsize=(4,3))

    ax2.hist(
        df[selected_feature],
        bins=20
    )

    ax2.set_title(f"{selected_feature} Distribution")

    st.pyplot(fig2)

# ---------------- FEATURES & TARGET ----------------

X = df.drop(['target', 'flower_name'], axis=1)

y = df['target']

# ---------------- TRAIN TEST SPLIT ----------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------- FEATURE SCALING ----------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# ---------------- MODEL ----------------

model = LogisticRegression()

model.fit(X_train, y_train)

# ---------------- PREDICTIONS ----------------

y_pred = model.predict(X_test)

# ---------------- EVALUATION ----------------

accuracy = accuracy_score(y_test, y_pred)

# ---------------- METRICS ----------------

st.subheader("📊 Model Performance")

m1, m2 = st.columns(2)

with m1:
    st.metric("Accuracy", round(accuracy, 4))

with m2:
    st.metric(
        "Correct Predictions",
        f"{(y_pred == y_test).sum()}/{len(y_test)}"
    )

# ---------------- CONFUSION MATRIX ----------------

st.subheader("📉 Confusion Matrix")

fig3, ax3 = plt.subplots(figsize=(20,12))

cm = confusion_matrix(y_test, y_pred)

ax3.imshow(cm)

ax3.set_title("Confusion Matrix")

ax3.set_xlabel("Predicted")

ax3.set_ylabel("Actual")

st.pyplot(fig3)

# ---------------- CLASSIFICATION REPORT ----------------

st.subheader("🧠 Classification Report")

report = classification_report(
    y_test,
    y_pred,
    output_dict=True
)

report_df = pd.DataFrame(report).transpose()

st.dataframe(report_df)

# ---------------- USER INPUT SECTION ----------------

st.markdown("---")

st.subheader("🌺 Predict Flower Type")

c1, c2 = st.columns(2)

with c1:

    sepal_length = st.slider(
        "Sepal Length (cm)",
        4.0,
        8.0,
        5.5
    )

    sepal_width = st.slider(
        "Sepal Width (cm)",
        2.0,
        5.0,
        3.0
    )

with c2:

    petal_length = st.slider(
        "Petal Length (cm)",
        1.0,
        7.0,
        4.0
    )

    petal_width = st.slider(
        "Petal Width (cm)",
        0.1,
        3.0,
        1.0
    )

# ---------------- INPUT DATA ----------------

input_data = pd.DataFrame([[
    sepal_length,
    sepal_width,
    petal_length,
    petal_width
]], columns=X.columns)

# ---------------- SCALE INPUT ----------------

input_data = scaler.transform(input_data)

# ---------------- PREDICT ----------------

prediction = model.predict(input_data)

flower_name = data.target_names[prediction[0]]

# ---------------- BUTTON ----------------

if st.button("Predict Flower"):

    st.success(
        f"🌸 Predicted Flower: {flower_name.upper()}"
    )

# ---------------- FOOTER ----------------

st.markdown("---")

st.info("with love made by ~Chaitanya ❤️")