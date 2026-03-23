
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from mlxtend.frequent_patterns import apriori, association_rules

st.set_page_config(layout="wide")
st.title("🚀 UAE Customer Intelligence Dashboard")

file = st.file_uploader("Upload Dataset", type=["csv"])

if file:
    df = pd.read_csv(file)

    st.subheader("📊 Overview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Customers", len(df))
    col2.metric("Avg Spend", int(df["Max_Spend"].mean()))
    col3.metric("Buy Rate", round((df["Will_Buy"]=="Yes").mean()*100,2))

    st.subheader("📈 Spend Distribution")
    fig = px.histogram(df, x="Max_Spend")
    st.plotly_chart(fig, use_container_width=True)

    # Encoding
    df_enc = df.copy()
    le_dict = {}
    for col in df_enc.columns:
        if df_enc[col].dtype == 'object':
            le = LabelEncoder()
            df_enc[col] = le.fit_transform(df_enc[col].astype(str))
            le_dict[col] = le

    # Classification
    st.subheader("🤖 Buyer Prediction Model")
    X = df_enc.drop("Will_Buy", axis=1)
    y = df_enc["Will_Buy"]

    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)

    clf = RandomForestClassifier()
    clf.fit(X_train,y_train)
    pred = clf.predict(X_test)

    st.write("Accuracy:", accuracy_score(y_test,pred))
    st.write("Precision:", precision_score(y_test,pred))
    st.write("Recall:", recall_score(y_test,pred))
    st.write("F1:", f1_score(y_test,pred))

    # ROC
    prob = clf.predict_proba(X_test)[:,1]
    fpr,tpr,_ = roc_curve(y_test,prob)
    roc_df = pd.DataFrame(dict(fpr=fpr,tpr=tpr))
    fig2 = px.line(roc_df,x="fpr",y="tpr",title="ROC Curve")
    st.plotly_chart(fig2, use_container_width=True)

    # Feature Importance
    imp = pd.DataFrame({
        "Feature": X.columns,
        "Importance": clf.feature_importances_
    }).sort_values(by="Importance", ascending=False)

    fig3 = px.bar(imp.head(10), x="Importance", y="Feature", orientation="h")
    st.plotly_chart(fig3, use_container_width=True)

    # Clustering
    st.subheader("🧩 Customer Segmentation")
    kmeans = KMeans(n_clusters=4)
    clusters = kmeans.fit_predict(X)
    df["Cluster"] = clusters

    pca = PCA(n_components=2)
    comp = pca.fit_transform(X)
    pca_df = pd.DataFrame(comp, columns=["PC1","PC2"])
    pca_df["Cluster"] = clusters

    fig4 = px.scatter(pca_df, x="PC1", y="PC2", color=pca_df["Cluster"].astype(str))
    st.plotly_chart(fig4, use_container_width=True)

    # Regression
    st.subheader("💰 Spend Prediction")
    y_reg = df_enc["Max_Spend"]
    X_reg = df_enc.drop("Max_Spend", axis=1)

    Xr_train,Xr_test,yr_train,yr_test = train_test_split(X_reg,y_reg,test_size=0.2)
    reg = RandomForestRegressor()
    reg.fit(Xr_train,yr_train)

    pred_reg = reg.predict(Xr_test)
    fig5 = px.scatter(x=yr_test, y=pred_reg, labels={"x":"Actual","y":"Predicted"})
    st.plotly_chart(fig5, use_container_width=True)

    # Association Rules
    st.subheader("🔗 Association Rules")
    basket = pd.get_dummies(df[["Categories","Color_Preference"]])
    freq = apriori(basket, min_support=0.1, use_colnames=True)
    rules = association_rules(freq, metric="lift", min_threshold=1)

    st.write(rules[["antecedents","consequents","support","confidence","lift"]].head())

    # New Predictions
    st.subheader("🔮 Predict New Customers")
    new = st.file_uploader("Upload new data", key="new")

    if new:
        new_df = pd.read_csv(new)
        for col in new_df.columns:
            if col in le_dict:
                new_df[col] = le_dict[col].transform(new_df[col].astype(str))
        new_pred = clf.predict(new_df)
        new_prob = clf.predict_proba(new_df)[:,1]
        result = pd.DataFrame({"Prediction": new_pred, "Probability": new_prob})
        st.write(result)
