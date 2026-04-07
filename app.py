import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split

from src.preprocessing import preprocessing_data
from src.model import train_model
from src.utils import evaluate_model

st.set_page_config(page_title="Churn Predition Model", layout="wide")
st.title("Customer Churn Prediction Using SVM")

st.sidebar.header("Model Settings")

uploaded_file = st.sidebar.file_uploader("Ipload Churn Dataset", type=['csv'])

C = st.sidebar.slider("C (Regularization)",0.1, 10.0, 1.0)
kernel = st.sidebar.selectbox("Kernel",["linear","rbf","poly"])
test_size = st.sidebar.slider("Test Size", 0.1,0.5,0.2)

# Main Application
if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.subheader("Datset Preview")
    st.dataframe(data.head(), use_container_width=True)
    if "Exited" not in data.columns:
        st.error("Error! Exited column not found in dataset")
        st.stop()
    X,y = preprocessing_data(data)
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=test_size, random_state=42)
    model = train_model(X_train,y_train,C,kernel)
    y_pred = model.predict(X_test)
    acc,report,cm = evaluate_model(y_test,y_pred)
    
    col1,col2 = st.columns(2)
    with col1:
        st.subheader("Accuracy")
        st.metric(label="Model Accuracy", value=round(acc,2)*100)
        st.subheader("Classification Report")
        st.text(report)
    with col2:
        st.subheader("Confusion Matrix")
        fig,ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)
        
    # Feature Distribution
    st.subheader("Feature Visualization")
    feature = st.selectbox("Select Feature", data.drop(columns=['Exited'],axis=1).columns)
    
    fig2,ax2 = plt.subplots()
    sns.histplot(data[feature], kde=True, ax=ax2)
    st.pyplot(fig2)
    
    st.success("Model Trained Successfully!")
else:
    st.info("Upload Your CSV File To Start!")