
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# 1. Load dataset
df = pd.read_csv("dataset/customers.csv")

# 2. Select features
X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

# 3. Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Train K-Means model
kmeans = KMeans(
    n_clusters=5,
    init="k-means++",
    random_state=42,
    n_init=10
)

# 5. Fit model and predict clusters
df["Cluster"] = kmeans.fit_predict(X_scaled)

# 6. Create model directory
os.makedirs("model", exist_ok=True)

# 7. Save trained model and scaler
joblib.dump(kmeans, "model/kmeans_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")

# 8. Save segmented customer data
df.to_csv("dataset/segmented_customers.csv", index=False)

# 9. Display cluster information
print("\nCustomer Segmentation Results")
print("--------------------------------")

print("\nNumber of customers in each cluster:")
print(df["Cluster"].value_counts().sort_index())

print("\nCluster-wise average characteristics:")
print(
    df.groupby("Cluster")[
        ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
    ].mean().round(2)
)

# 10. Visualize clusters
plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    hue="Cluster",
    palette="viridis",
    s=100
)

# Display cluster centroids in original scale
centers = scaler.inverse_transform(kmeans.cluster_centers_)

plt.scatter(
    centers[:, 0],
    centers[:, 1],
    marker="X",
    s=250,
    color="red",
    label="Centroids"
)

plt.title("Customer Segmentation Using K-Means")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend()
plt.grid(True)
plt.show()

print("\nModel trained and saved successfully!")
