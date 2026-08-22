import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px


# 1. Load the Titanic dataset.
df = sns.load_dataset("titanic")



# 2. Explore the data
print(df.head())
print(df.shape)
print(df.columns)
print(df.info())


# -  **Count plots**
print(df["survived"].value_counts())

plt.figure(figsize=(8, 6))
sns.countplot(data=df , x="survived" ,hue="survived" , palette=["#851414", "#024D31"], legend=False)

plt.title("Titanic Survival Distribution")
plt.xlabel("Survival Status")
plt.ylabel("Number of Passengers")

plt.xticks([0,1] , ["Didn't Survive", "Survived"])

plt.show()



plt.figure(figsize=(8, 6))
sns.countplot(data=df , x="sex" , hue="survived" , palette=["#851414", "#024D31"] )
plt.title("Survival Distribution by Gender")
plt.xlabel("Gender")
plt.ylabel("Number of Passengers")
plt.legend(
    title="Survival Status",
    labels=["Didn't Survive", "Survived"]
)
plt.show()




# -  **Bar plot**
print(df.groupby("sex")["survived"].mean())

plt.figure(figsize=(8, 6))
sns.barplot(data=df, x="sex", y="survived")

plt.title("Survival Rate by Gender")
plt.xlabel("Gender")
plt.ylabel("Survival Rate")
plt.ylim(0, 1)

plt.show()




# -  **Histograms**
plt.figure(figsize=(8, 6))

sns.histplot(
    data=df,
    x="age" ,
    bins=20,
    kde=True
)

plt.title("Age Distribution of Titanic Passengers")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")

plt.show()




# - **Box plots**
plt.figure(figsize=(8, 6))

sns.boxplot(
    data=df,
    x="class",
    y="age"
)

plt.title("Age Distribution by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Age")

plt.show()



plt.figure(figsize=(8, 6))

sns.boxplot(
    data=df,
    x="class",
    y="fare"
)

plt.title("Fare Distribution by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Fare")

plt.show()



#    - **Scatter plots**
plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="age",
    y="fare" ,
    hue="survived"
)

plt.title("Age vs Fare")
plt.xlabel("Age")
plt.ylabel("Fare")
plt.legend(
    title="Survival",
    labels=["Did Not Survive", "Survived"]
)

plt.show()



#  - **Heatmaps**
numeric_df = df[ ["survived","pclass","age","sibsp","parch","fare" ]]
correlation = numeric_df.corr()

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.show()



### **Bonus** ###
survival_counts = df["survived"].value_counts().reset_index()
survival_counts.columns = ["Survival", "Count"]

fig= px.bar(
    survival_counts,
    x="Survival",
    y="Count",
    title="Titanic Survival Distribution",
    text="Count"
)

fig.update_xaxes(
    tickvals=[0, 1],
    ticktext=["Didn't Survive", "Survived"]
)

fig.show()



fig = px.histogram(
    df,
    x="sex",
    color="survived",
    barmode="group",
    title="Survival Distribution by Gender",
    labels={
        "sex": "Gender",
        "survived": "Survival Status"
    }
)

fig.show()



fig = px.histogram(
    df,
    x="age",
    nbins=20,
    title="Age Distribution of Titanic Passengers",
    labels={
        "age": "Age",
        "count": "Number of Passengers"
    }
)

fig.update_traces(
    marker_line_width=1,
    opacity=0.8
)


fig.show()


fig = px.box(
    df,
    x="class",
    y="fare",
    color="class",
    title="Fare Distribution by Passenger Class",
    labels={
        "class": "Passenger Class",
        "fare": "Fare"
    },
    points="outliers"
)

fig.show()



fig = px.scatter(
    df,
    x="age",
    y="fare",
    color="survived",
    title="Age vs Fare by Survival",
    labels={
        "age": "Age",
        "fare": "Fare",
        "survived": "Survival Status"
    },
    hover_data=["sex", "class"] ,
    color_discrete_map={
        0: "#C35757",
        1: "#428375"
    }
)

fig.show()



correlation = df[["survived", "pclass", "age", "sibsp", "parch", "fare"]].corr()

fig = px.imshow(
    correlation,
    text_auto=".2f",
    color_continuous_scale="RdBu_r",
    title="Titanic Correlation Heatmap"
)

fig.show()















