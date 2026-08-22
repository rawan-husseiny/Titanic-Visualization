import dash
from dash import dcc, html
import plotly.express as px
import seaborn as sns
import pandas as pd


df = sns.load_dataset("titanic")



app = dash.Dash(__name__)



survival_counts = df["survived"].value_counts().reset_index()
survival_counts.columns = ["Survival", "Count"]

fig_survival = px.bar(
    survival_counts,
    x="Survival",
    y="Count",
    color= "Survival",
    title="Titanic Survival Distribution",
    text="Count"
)

fig_survival.update_xaxes(
    tickvals=[0, 1],
    ticktext=["Did Not Survive", "Survived"]
)



fig_gender = px.histogram(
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


fig_age = px.histogram(
    df,
    x="age",
    nbins=20,
    title="Age Distribution of Titanic Passengers",
    labels={
        "age": "Age",
        "count": "Number of Passengers"
    }
)

fig_age.update_traces(
    marker_line_width=1,
    opacity=0.8
)



fig_fare = px.box(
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


fig_scatter = px.scatter(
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
    hover_data=["sex", "class"],
    color_discrete_map={
        "0": "#7C1717",
        "1": "#095D4B"
    }
)



correlation =df[["survived", "pclass", "age", "sibsp", "parch", "fare"]].corr()

fig_corr = px.imshow(
    correlation,
    text_auto=".2f",
    color_continuous_scale="RdBu_r",
    title="Titanic Correlation Heatmap"
)



app.layout = html.Div(
    [
        html.H1(
            "Titanic Data Visualization Dashboard",
            style={
                "textAlign": "center",
                "marginBottom": "30px"
            }
        ),


        html.Div(
            [
                dcc.Graph(
                    figure=fig_survival,
                    style={"width": "50%"}
                ),

                dcc.Graph(
                    figure=fig_gender,
                    style={"width": "50%"}
                )
            ],
            style={
                "display": "flex",
                "gap": "20px"
            }
        ),

        # Second Row
        html.Div(
            [
                dcc.Graph(
                    figure=fig_age,
                    style={"width": "50%"}
                ),

                dcc.Graph(
                    figure=fig_fare,
                    style={"width": "50%"}
                )
            ],
            style={
                "display": "flex",
                "gap": "20px"
            }
        ),

        # Third Row
        html.Div(
            [
                dcc.Graph(
                    figure=fig_scatter,
                    style={"width": "50%"}
                ),

                dcc.Graph(
                    figure=fig_corr,
                    style={"width": "50%"}
                )
            ],
            style={
                "display": "flex",
                "gap": "20px"
            }
        )
    ]
)



if __name__ == "__main__":
    app.run(debug=True)