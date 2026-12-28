import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Titanic ML Dashboard",
    page_icon="🚢",
    layout="wide"
)

st.title("🚢 Titanic Machine Learning Dashboard")

st.markdown("""
Welcome to the Titanic Machine Learning Application.

This application provides:
- Dataset overview
- Exploratory Data Analysis
- Classification model comparison
- Regression model comparison
- Passenger prediction
""")

# Load dataset
df = pd.read_csv("data/raw/titanic.csv")

# Sidebar navigation
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    ["Home", "Dataset Overview", "EDA",
     "Classification", "Regression", "Prediction"]
)

if page == "Home":

    st.header("Welcome to Titanic ML Project")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Passengers", df.shape[0])
    col2.metric("Total Features", df.shape[1])
    col3.metric("Survival Rate", f"{df['survived'].mean()*100:.2f}%")

elif page == "Dataset Overview":

    st.header("Dataset Overview")
    st.dataframe(df.head())

    st.subheader("Missing Values")
    st.dataframe(df.isnull().sum())

elif page == "EDA":

    st.header("Exploratory Data Analysis")

    fig, ax = plt.subplots()
    sns.countplot(data=df, x="survived", ax=ax)
    ax.set_title("Passenger Survival Distribution")
    st.pyplot(fig)

    fig, ax = plt.subplots()
    sns.countplot(data=df, x="sex", hue="survived", ax=ax)
    ax.set_title("Survival by Gender")
    st.pyplot(fig)

    fig, ax = plt.subplots()
    sns.countplot(data=df, x="pclass", hue="survived", ax=ax)
    ax.set_title("Survival by Passenger Class")
    st.pyplot(fig)

elif page == "Classification":

    st.header("Classification Model Comparison")

    results = pd.read_csv("classification_results.csv")
    st.dataframe(results)

    fig, ax = plt.subplots()
    sns.barplot(data=results, x="Model", y="Accuracy", ax=ax)
    ax.set_title("Classification Accuracy")
    plt.xticks(rotation=20)
    st.pyplot(fig)

elif page == "Regression":

    st.header("Regression Model Comparison")

    results = pd.read_csv("regression_results.csv")
    st.dataframe(results)

    fig, ax = plt.subplots()
    sns.barplot(data=results, x="Model", y="R2 Score", ax=ax)
    ax.set_title("Regression R2 Score")
    plt.xticks(rotation=20)
    st.pyplot(fig)

elif page == "Prediction":

    st.header("Passenger Prediction")

    st.subheader("Enter Passenger Details")

    col1, col2 = st.columns(2)

    with col1:
        pclass = st.selectbox("Passenger Class", [1, 2, 3])
        sex = st.selectbox("Gender", ["male", "female"])
        age = st.number_input("Age", min_value=0, max_value=100, value=25)
        sibsp = st.number_input("Number of Siblings/Spouses", min_value=0, max_value=10, value=0)

    with col2:
        parch = st.number_input("Number of Parents/Children", min_value=0, max_value=10, value=0)
        fare = st.number_input("Ticket Fare", min_value=0.0, value=30.0)
        embarked = st.selectbox("Embarked Port", ["S", "C", "Q"])
        alone = st.selectbox("Travelling Alone?", [True, False])

    passenger = pd.DataFrame({
        'pclass': [pclass],
        'sex': [sex],
        'age': [age],
        'sibsp': [sibsp],
        'parch': [parch],
        'fare': [fare],
        'embarked': [embarked],
        'alone': [alone]
    })

    st.subheader("Classification Prediction")

    if st.button("Predict Survival"):

        import joblib

        model = joblib.load("models/best_classification_model.pkl")

        prediction = model.predict(passenger)[0]

        if prediction == 1:
            st.success("Passenger is predicted to SURVIVE!")
        else:
            st.error("Passenger is predicted NOT TO SURVIVE.")

    st.subheader("Regression Prediction")

    if st.button("Predict Ticket Fare"):

        import joblib

        model = joblib.load("models/best_regression_model.pkl")

        fare_prediction = model.predict(
            passenger.drop(columns=['fare'])
        )[0]

        st.success(f"Estimated Ticket Fare: {fare_prediction:.2f}")