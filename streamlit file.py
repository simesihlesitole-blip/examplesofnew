# app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(page_title="Employee Attrition Prediction", layout="wide")

st.title("💼 Employee Attrition Prediction Dashboard")

st.markdown("""
This dashboard helps HR analyze employee data and predict **who is likely to leave** using a Random Forest model.
""")

# -----------------------------
# Step 1: Load dataset
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")
    return df

df = load_data()

st.subheader("📊 Data Preview")
st.dataframe(df.head())

# -----------------------------
# Step 2: Exploratory Data Analysis (EDA)
# -----------------------------
st.subheader("🔍 Exploratory Data Analysis")

col1, col2 = st.columns(2)
with col1:
    st.write("**Attrition Count**")
    fig1, ax1 = plt.subplots()
    sns.countplot(x="Attrition", data=df, palette="coolwarm", ax=ax1)
    st.pyplot(fig1)

with col2:
    st.write("**Age Distribution**")
    fig2, ax2 = plt.subplots()
    sns.histplot(df["Age"], kde=True, bins=20, color="teal", ax=ax2)
    st.pyplot(fig2)

st.write("**Correlation Heatmap (Numerical Features)**")
fig3, ax3 = plt.subplots(figsize=(8, 5))
sns.heatmap(df.select_dtypes(include=np.number).corr(), cmap="coolwarm", annot=True, fmt=".2f", ax=ax3)
st.pyplot(fig3)

# -----------------------------
# Step 3: Preprocessing
# -----------------------------
st.subheader("⚙️ Data Preprocessing")

# Encode categorical variables
le = LabelEncoder()
df["Attrition"] = le.fit_transform(df["Attrition"])

X = df.drop("Attrition", axis=1)
X = pd.get_dummies(X, drop_first=True)
y = df["Attrition"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

st.success("✅ Data encoded and split into training and testing sets.")

# -----------------------------
# Step 4: Model Training
# -----------------------------
st.subheader("🧠 Train Random Forest Model")

if st.button("Train Model"):
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["Stay", "Leave"], output_dict=True)

    st.metric("Model Accuracy", f"{acc*100:.2f}%")

    st.write("**Confusion Matrix**")
    fig4, ax4 = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax4)
    st.pyplot(fig4)

    st.write("**Classification Report**")
    st.json(report)

    # Feature Importance
    st.write("**Top 10 Important Features**")
    feature_importance = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(10)
    fig5, ax5 = plt.subplots()
    sns.barplot(x=feature_importance.values, y=feature_importance.index, palette="viridis", ax=ax5)
    st.pyplot(fig5)
