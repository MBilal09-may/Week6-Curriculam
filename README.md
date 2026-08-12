# Customer Segmentation using K-Means

## What is this project

This project is about grouping customers based on their age, annual income and spending score.

I used K-Means clustering to divide the customers into different groups. I also used PCA to reduce the data to two dimensions so the clusters can be visualized.

The goal is to understand different types of customers and see how their spending behavior differs.

## Dataset

The project uses the Mall Customers dataset.

The main columns are:

- Customer ID
- Gender
- Age
- Annual Income (k$)
- Spending Score (1-100)

For clustering, I used:

- Age
- Annual Income (k$)
- Spending Score (1-100)

Customer ID and Gender were not used for clustering.

## What the project contains

- Data exploration
- Feature selection
- Feature scaling using StandardScaler
- K-Means clustering
- Elbow method
- PCA for dimensionality reduction
- Cluster analysis
- Cluster visualization
- Streamlit app for customer segmentation

## K-Means

K-Means was used to divide the customers into 6 groups.

The Elbow method was used to decide the number of clusters. The graph showed that 6 clusters was a suitable choice for this dataset.

## Customer Segments

The clusters were analyzed using the average age, income and spending score of each group.

- Cluster 0: Older, middle-income, average spending
- Cluster 1: Young, high-income, high spending
- Cluster 2: Young, low-income, high spending
- Cluster 3: Young, middle-income, moderate spending
- Cluster 4: Middle-aged, high-income, low spending
- Cluster 5: Middle-aged, low-income, low spending

## PCA

PCA was used to reduce the three clustering features to two principal components.

This makes it easier to visualize the six customer groups on a 2D graph.

## Streamlit App

The Streamlit app has four main sections.

### Home

Gives a short explanation of the project, K-Means and PCA.

### Dataset

Shows the dataset, basic information and the distribution of customers across the clusters.

### Customer Segmentation

The user can enter:

- Age
- Annual Income
- Spending Score

The app predicts which cluster the customer belongs to and gives a short description of that segment.

### Visualization

Shows the customer clusters using PCA and a scatter plot.

## How to run the project

Install the required packages:

    pip install -r requirements.txt

Run the Streamlit app:

    streamlit run app.py

The app should then open in your browser.

## Technologies used

- Python
- Pandas
- Scikit-learn
- Matplotlib
- Streamlit
- Joblib

## Project structure

    week6-customer-segmentation/
    |
    ├── app.py
    ├── Mall_Customers.csv
    ├── requirements.txt
    ├── README.md
    ├── .gitignore
    |
    ├── models/
    │   ├── kmeans_model.pkl
    │   ├── scaler.pkl
    │   └── pca.pkl
    |
    ├── src/
    │   └── predict.py
    |
    └── notebooks/
        └── customer_segmentation.ipynb

## Conclusion

This project helped me understand how unsupervised learning can be used to find groups in data without having predefined labels.

K-Means was used to create the customer groups and PCA was used to visualize them. The Streamlit app makes it possible to enter a customer's information and see which segment they belong to.
