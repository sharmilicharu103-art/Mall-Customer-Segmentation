
# 1. Importing Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 2. Loading Dataset
df = pd.read_csv("Mall_Customers.csv")

# 3. Data Understanding
print(df.head())
print(df.tail())
print(df.shape)
print(df.dtypes)
print(df.info())
print(df.describe())

# 4. Data Cleaning
print("Missing Values:")
print(df.isnull().sum())

print("Duplicate Values:", df.duplicated().sum())

df = df.drop_duplicates()
df = df.dropna()

# 5. Exploratory Data Analysis
plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x='Annual Income (k$)',
    y='Spending Score (1-100)'
)

plt.title("Annual Income vs Spending Score")
plt.tight_layout()
plt.show()

# 6. Feature Selection
features = [
    'Annual Income (k$)',
    'Spending Score (1-100)'
]

X = df[features]

print(X.head())

# 7. Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(X_scaled[:10])

# 8. Elbow Method
WCSS = []

for k in range(1, 11):
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)
    WCSS.append(kmeans.inertia_)

plt.figure(figsize=(6, 5))
plt.plot(range(1, 11), WCSS, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.xticks(range(1, 11))
plt.tight_layout()
plt.show()

# 9. Silhouette Score
silhouette_scores = {}

for k in range(2, 11):
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X_scaled)

    score = silhouette_score(X_scaled, labels)

    silhouette_scores[k] = score

    print("Cluster:", k, "Score:", score)

# 10. Best Cluster Selection
best_k = max(silhouette_scores, key=silhouette_scores.get)

print("Best Number of Clusters:", best_k)

# 11. Final Model Building
final_model = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

df["Cluster"] = final_model.fit_predict(X_scaled)

print(df.head())

# 12. Cluster Visualization
plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    hue='Cluster',
    palette='Set1',
    s=100
)

plt.title("Mall Customer Segmentation")
plt.tight_layout()
plt.show()

# 13. Cluster Distribution
print(df["Cluster"].value_counts().sort_index())
