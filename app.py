import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

st.set_page_config(
    page_title="Mall Customer Segmentation",
    page_icon="🛍️",
    layout="wide"
)

st.title("Mall Customer Segmentation")
st.write("Customer Segmentation using K-Means Clustering")

@st.cache_data
def load_data():
    return pd.read_csv("Mall_Customers.csv")

df = load_data()

st.subheader("Dataset Preview")
st.dataframe(df.head())

st.write("Dataset Shape:", df.shape)

st.subheader("Dataset Information")
st.write(df.dtypes)

st.subheader("Missing Values")
st.write(df.isnull().sum())

df = df.drop_duplicates()
df = df.dropna()

features = [
    'Annual Income (k$)',
    'Spending Score (1-100)'
]

X = df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

WCSS = []

for k in range(1, 11):
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(X_scaled)
    WCSS.append(model.inertia_)

st.subheader("Elbow Method")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(range(1, 11), WCSS, marker='o')
ax.set_xlabel("Number of Clusters")
ax.set_ylabel("WCSS")
ax.set_title("Elbow Method")
st.pyplot(fig)

scores = {}

for k in range(2, 11):
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X_scaled)

    scores[k] = silhouette_score(X_scaled, labels)

best_k = max(scores, key=scores.get)

st.success(f"Best Number of Clusters: {best_k}")

score_df = pd.DataFrame({
    "Number of Clusters": list(scores.keys()),
    "Silhouette Score": list(scores.values())
})

st.subheader("Silhouette Scores")
st.dataframe(score_df)

kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(X_scaled)

st.subheader("Customer Clusters")

fig, ax = plt.subplots(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    hue='Cluster',
    palette='Set1',
    s=100,
    ax=ax
)

ax.set_title("Mall Customer Segmentation")
st.pyplot(fig)

st.subheader("Predict Customer Cluster")

income = st.number_input(
    "Annual Income (k$)",
    min_value=0.0,
    max_value=200.0,
    value=50.0
)

spending = st.number_input(
    "Spending Score (1-100)",
    min_value=1.0,
    max_value=100.0,
    value=50.0
)

if st.button("Predict Cluster"):

    user_data = pd.DataFrame(
        [[income, spending]],
        columns=features
    )

    user_scaled = scaler.transform(user_data)

    prediction = kmeans.predict(user_scaled)

    st.success(
        f"Customer belongs to Cluster {prediction[0]}"
    )

st.subheader("Cluster Distribution")
cluster_count = df["Cluster"].value_counts().sort_index()
st.bar_chart(cluster_count)
st.write("---")
st.write("Project: Mall Customer Segmentation")
st.write("Algorithm: K-Means Clustering")
