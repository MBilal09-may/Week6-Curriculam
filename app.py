import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from src.predict import predict_cluster
model = joblib.load('models/kmeans_model.pkl')
scaler = joblib.load('models/scaler.pkl')
pca = joblib.load('models/pca.pkl')
df= pd.read_csv('Mall_Customers_Clustered.csv')




st.set_page_config(page_title='Customer Segmentation', layout='wide')

#Sidebar Selection

st.sidebar.title('Customer Segmentation')
choice = st.sidebar.selectbox('Navigation',["Home","Dataset","Customer Segmentation","Visualization"])

#Home Page

if choice == "Home":
    st.title('Customer Segmentation Web Application')
    st.write("""
    This web appication allows you to perform customer segmentation using KMeans clustering. You can view the dataset, perform segmentation, and visualise the results.
    """)
    st.write("KMeans clustering is an unsupervised machine learning algorithm that groups similar data points into clustering. In this case, we will use it to segment customers based on their purchasing behaviour.")
    st.write("PCA (Principal Compenent Analysis) is a dimensionality reduction technique that is used to reduce the number of features in the dataset while retaining most of the information. It helps to visualise the data in 2D or 3D space.")
    st.write("The project's purpose is to segment customers based on their purchasing behaviour and visualise the resutls using PCA.")

#Dataset Page
if choice == "Dataset":
    st.title("Dataset")
    st.write('The dataset used in this project is the Mall Customers dataset, which contains information about customers such as their age, gender')
    st.dataframe(df)
    st.write(f'The dataset contains {df.shape[0]} rows and {df.shape[1]} columns.')
    st.write('The dataset contains the following columns:')
    for col in df.columns:
        st.write(f'- {col}')
    st.write('The average age of customers is {: .2f} years.'.format(df["Age"].mean()))
    st.write('The average annual income of customers is {: .2f} k$.'.format(df["Annual Income (k$)"].mean()))
    st.write('Cluster distribution:')
    cluster_counts = df['Cluster'].value_counts().sort_index()
    st.bar_chart(cluster_counts)

#Customer Segmentation Page
if choice == "Customer Segmentation":
    st.title("Customer Segmentation")
    st.write('In this section, you can perform customer segmentation by entering the customer details.')
    st.write("Please enter the following details:")
    age = st.number_input("Age",min_value=18,max_value=70,value=30)
    annual_income = st.number_input("Annual Income (k$)",
    min_value=15,max_value=150,value=50)
    spending_score = st.number_input("Spending Score (1-100)",
    min_value=1,max_value=100,value=50)
    cluster_descriptions = {
    0: "Older, middle-income, average spending",
    1: "Young, high-income, high spending",
    2: "Young, low-income, high spending",
    3: "Young, middle-income, moderate spending",
    4: "Middle-aged, high-income, low spending",
    5: "Middle-aged, low-income, low spending"
}
    if st.button("Predict Cluster"):
        input_data = [[age, annual_income, spending_score]]
        cluster = predict_cluster(input_data)
        st.success(f'The customer belongs to cluster {cluster}.')
        st.write(f'Description: {cluster_descriptions[cluster]}')

#Visualization Page
if choice == "Visualization":
    features = df[['Age', "Annual Income (k$)", 'Spending Score (1-100)']]
    scaled_features = scaler.transform(features)
    x_pca = pca.transform(scaled_features)
    fig, ax =plt.subplots()
    ax.scatter(x_pca[:, 0], x_pca[:, 1], c=df['Cluster'])
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.set_title("PCA Visualisation of Customer Segmentation")
    st.pyplot(fig) 



