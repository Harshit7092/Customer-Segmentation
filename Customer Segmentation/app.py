
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="🛍️",
    layout="wide"
)

# -------------------------------
# LOAD DATA AND MODEL
# -------------------------------

@st.cache_data
def load_data():
    return pd.read_csv("dataset/segmented_customers.csv")

@st.cache_resource
def load_model():
    model = joblib.load("model/kmeans_model.pkl")
    scaler = joblib.load("model/scaler.pkl")
    return model, scaler

df = load_data()
kmeans, scaler = load_model()

# -------------------------------
# CLUSTER NAMES
# -------------------------------

cluster_names = {
    0: "Average Customers",
    1: "Premium Customers",
    2: "Enthusiastic Spenders",
    3: "Careful High-Income Customers",
    4: "Low-Value Customers"
}

df["Customer Type"] = df["Cluster"].map(cluster_names)

# -------------------------------
# SIDEBAR
# -------------------------------

st.sidebar.title("🛍️ Customer Analytics")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Cluster Analysis",
        "Customer Data",
        "Customer Prediction",
        "About Project"
    ]
)

# -------------------------------
# DASHBOARD
# -------------------------------

if page == "Dashboard":

    st.title("📊 Customer Segmentation Dashboard")

    st.write(
        "Analyze customer behaviour using "
        "K-Means Clustering Machine Learning."
    )

    # KPI metrics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", len(df))
    col2.metric("Total Clusters", 5)
    col3.metric(
        "Average Income",
        f"${df['Annual Income (k$)'].mean():.1f}k"
    )
    col4.metric(
        "Average Spending",
        f"{df['Spending Score (1-100)'].mean():.1f}"
    )

    st.divider()

    # Customer cluster visualization
    st.subheader("Customer Segmentation Visualization")

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.scatterplot(
        data=df,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        hue="Customer Type",
        palette="viridis",
        s=80,
        ax=ax
    )

    centers = scaler.inverse_transform(
        kmeans.cluster_centers_
    )

    ax.scatter(
        centers[:, 0],
        centers[:, 1],
        marker="X",
        color="red",
        s=220,
        label="Centroids"
    )

    ax.set_title("Customer Groups Using K-Means")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")

    st.pyplot(fig)
    plt.close(fig)

    # Cluster distribution
    st.subheader("Customer Distribution")

    distribution = (
        df["Customer Type"]
        .value_counts()
        .rename_axis("Customer Type")
        .reset_index(name="Number of Customers")
    )

    st.bar_chart(
        distribution.set_index("Customer Type")
    )

    st.dataframe(distribution, use_container_width=True)


# -------------------------------
# CUSTOMER DATA
# -------------------------------

# -------------------------------
# CLUSTER ANALYSIS
# -------------------------------

elif page == "Cluster Analysis":

    st.title("📊 Customer Cluster Analysis")

    st.write(
        "Explore the characteristics of each customer "
        "segment and understand their shopping behaviour."
    )

    # Calculate cluster statistics
    cluster_summary = df.groupby("Cluster").agg(
        Customers=("Cluster", "count"),
        Average_Age=("Age", "mean"),
        Average_Income=("Annual Income (k$)", "mean"),
        Average_Spending=("Spending Score (1-100)", "mean")
    ).reset_index()

    cluster_summary["Customer Type"] = (
        cluster_summary["Cluster"].map(cluster_names)
    )

    # Display cluster distribution
    st.subheader("Customer Distribution by Cluster")

    st.bar_chart(
        cluster_summary.set_index("Customer Type")["Customers"]
    )

    st.divider()

    # Select a cluster
    st.subheader("Explore Individual Customer Groups")

    selected_cluster = st.selectbox(
        "Select Customer Segment",
        sorted(df["Cluster"].unique()),
        format_func=lambda x: cluster_names[int(x)]
    )

    # Get selected cluster data
    selected_data = df[
        df["Cluster"] == selected_cluster
    ]

    selected_info = cluster_summary[
        cluster_summary["Cluster"] == selected_cluster
    ].iloc[0]

    # Display selected cluster information
    st.header(
        f"🎯 {cluster_names[int(selected_cluster)]}"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Customers",
        int(selected_info["Customers"])
    )

    col2.metric(
        "Average Income",
        f"${selected_info['Average_Income']:.2f}k"
    )

    col3.metric(
        "Average Spending Score",
        f"{selected_info['Average_Spending']:.2f}"
    )

    st.divider()

    # Average age
    st.subheader("Customer Characteristics")

    st.write(
        f"Average Customer Age: "
        f"{selected_info['Average_Age']:.1f} years"
    )

    # Visualize selected cluster
    st.subheader("Customer Group Visualization")

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.scatterplot(
        data=df,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        color="lightgray",
        alpha=0.3,
        ax=ax
    )

    sns.scatterplot(
        data=selected_data,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        s=100,
        ax=ax
    )

    ax.set_title(
        f"{cluster_names[int(selected_cluster)]}"
    )

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # Marketing recommendations
    marketing_strategies = {
        0: "Offer loyalty rewards, discounts and personalized "
           "product recommendations to increase spending.",

        1: "Provide premium memberships, exclusive products "
           "and VIP shopping experiences.",

        2: "Offer attractive product bundles and premium "
           "products to maintain their high spending.",

        3: "Use personalized discounts, special offers and "
           "exclusive deals to encourage more purchases.",

        4: "Use budget-friendly offers, discounts and "
           "affordable product recommendations."
    }

    st.subheader("💡 Recommended Marketing Strategy")

    st.info(
        marketing_strategies[int(selected_cluster)]
    )

    # Display customer records
    st.subheader("Customers in This Segment")

    st.dataframe(
        selected_data,
        use_container_width=True
    )

    st.success("Cluster analysis completed successfully!")


elif page == "Customer Data":

    st.title("👥 Customer Records")

    st.write("Explore all customer records and their assigned groups.")

    st.dataframe(
        df,
        use_container_width=True
    )

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Customer Data CSV",
        data=csv,
        file_name="segmented_customers.csv",
        mime="text/csv"
    )


# -------------------------------
# CUSTOMER PREDICTION
# -------------------------------

elif page == "Customer Prediction":

    st.title("🔮 Predict Customer Segment")

    st.write(
        "Enter customer information to identify "
        "which customer group they belong to."
    )

    income = st.number_input(
        "Annual Income (in thousands of dollars)",
        min_value=0.0,
        max_value=500.0,
        value=50.0
    )

    spending = st.slider(
        "Spending Score",
        min_value=1,
        max_value=100,
        value=50
    )

    if st.button("Predict Customer Segment"):

        input_data = pd.DataFrame(
            [[income, spending]],
            columns=[
                "Annual Income (k$)",
                "Spending Score (1-100)"
            ]
        )

        scaled_data = scaler.transform(input_data)

        prediction = kmeans.predict(scaled_data)[0]

        st.success("Prediction Completed!")

        st.subheader(
            cluster_names[prediction]
        )

        st.write(
            f"Assigned Cluster: {prediction}"
        )

        st.write(
            "The customer belongs to the identified "
            "segment based on income and spending behaviour."
        )


# -------------------------------
# ABOUT PROJECT
# -------------------------------

elif page == "About Project":

    st.title("ℹ️ About This Project")

    st.write("""
    ## Customer Segmentation Using Machine Learning

    This project uses the K-Means Clustering algorithm
    to divide customers into five groups.

    ### Technologies Used
    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Matplotlib
    - Seaborn
    - Streamlit

    ### Machine Learning Concepts
    - Unsupervised Learning
    - K-Means Clustering
    - Feature Scaling
    - Elbow Method
    - Centroid Initialization

    ### Dataset
    Mall Customers Dataset

    ### Objective
    To identify different customer groups based on
    annual income and spending behaviour.
    """)

    st.info(
        "Developed as a Machine Learning Mini Project."
    )
