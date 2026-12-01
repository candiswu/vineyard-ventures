"""Vineyard Ventures: explore red wine measurements and predict quality.

Run with:  python app.py   then open http://127.0.0.1:8050
"""
import dash
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output, dcc, html

import model as m

WINE = "#7A1F2B"
ROSE = "#C98A8F"
GREY = "#8C8C8C"
FONT = dict(family="-apple-system, Helvetica Neue, Arial, sans-serif", size=12,
            color="#2B2B2B")

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP],
                title="Vineyard Ventures")


def style_fig(fig, height=300):
    fig.update_layout(height=height, margin=dict(l=50, r=20, t=10, b=40),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=FONT, showlegend=False)
    fig.update_xaxes(gridcolor="#EEE6DF", zeroline=False)
    fig.update_yaxes(gridcolor="#EEE6DF", zeroline=False)
    return fig


def slider(feature):
    s = m.slider_specs[feature]
    return html.Div(className="slider-block", children=[
        html.Label(feature),
        dcc.Slider(id=f"s-{feature}", min=s["min"], max=s["max"], value=s["value"],
                   step=(s["max"] - s["min"]) / 100,
                   marks={s["min"]: f"{s['min']:g}", s["max"]: f"{s['max']:g}"},
                   tooltip={"placement": "top"},
                   allow_direct_input=False),
    ])


importance_fig = style_fig(go.Figure(go.Bar(
    x=m.importance.values, y=m.importance.index, orientation="h",
    marker_color=WINE, hovertemplate="%{y}: %{x:.2f}<extra></extra>")), height=320)
importance_fig.update_xaxes(title="Importance in the model")

half = (len(m.FEATURES) + 1) // 2

# ---- Layout -----------------------------------------------------------------

app.layout = dbc.Container(fluid=True, className="page", children=[
    html.Header(className="header", children=[
        html.H1("Vineyard Ventures"),
        html.P(f"Explore lab measurements of {len(m.wine):,} Portuguese red wines "
               "and see which ones tasters rated highly."),
        html.P("Updated 2026 version of a 2024 datathon team project (finalist).",
               className="small-note"),
    ]),

    html.H2("Explore a measurement"),
    dbc.Row(className="g-3", children=[
        dbc.Col(md=4, children=[
            html.Div(className="panel fill", children=[
                dcc.Dropdown(id="attr", options=m.FEATURES, value="alcohol",
                             clearable=False),
                html.Div(id="attr-text", className="mt-3"),
            ])
        ]),
        dbc.Col(md=4, children=[
            html.Div(className="panel fill", children=[
                html.H3("Rated 6+ vs. below 6"),
                dcc.Graph(id="hist", config={"displayModeBar": False}),
            ])
        ]),
        dbc.Col(md=4, children=[
            html.Div(className="panel fill", children=[
                html.H3("By taster score"),
                dcc.Graph(id="box", config={"displayModeBar": False}),
            ])
        ]),
    ]),

    html.H2("Predict a wine"),
    dbc.Row(className="g-3", children=[
        dbc.Col(md=7, children=[
            html.Div(className="panel", children=[
                html.P("Sliders start at a typical wine (the median of each "
                       "measurement). Move them to describe a different wine.",
                       className="small-note"),
                dbc.Row([
                    dbc.Col([slider(f) for f in m.FEATURES[:half]]),
                    dbc.Col([slider(f) for f in m.FEATURES[half:]]),
                ]),
                dbc.Button("Reset to typical wine", id="reset", size="sm",
                           outline=True, color="secondary", className="mt-2"),
            ])
        ]),
        dbc.Col(md=5, children=[
            html.Div(className="panel result", children=[
                html.H3("Chance tasters rate it 6 or higher"),
                html.Div(id="result"),
            ]),
            html.Div(className="panel mt-3", children=[
                html.H3("What drives the model"),
                dcc.Graph(id="importance", figure=importance_fig,
                          config={"displayModeBar": False}),
            ]),
        ]),
    ]),

    html.H2("About the model"),
    html.Div(className="panel", children=[
        dbc.Row([
            dbc.Col(md=6, children=[
                html.P([html.B("Question. "),
                        "Can a wine's lab measurements predict whether tasters "
                        f"rate it {m.GOOD_THRESHOLD} or higher out of 10?"]),
                html.P([html.B("Data. "),
                        f"{m.n_raw:,} red wines from the UCI Wine Quality dataset "
                        f"(Cortez et al., 2009). {m.n_duplicates} exact duplicate "
                        f"rows were removed, leaving {len(m.wine):,}. "
                        f"{m.metrics['share_good']:.0%} are rated 6 or higher."]),
                html.P([html.B("Model. "),
                        "Random forest with 200 trees, trained once when the "
                        f"app starts on {m.metrics['n_train']:,} wines and "
                        f"tested on {m.metrics['n_test']} it never saw."]),
            ]),
            dbc.Col(md=6, children=[
                html.Table(className="metrics", children=[html.Tbody([
                    html.Tr([html.Td("Accuracy on test wines"),
                             html.Td(f"{m.metrics['accuracy']:.0%}")]),
                    html.Tr([html.Td("Always guessing the more common group"),
                             html.Td(f"{m.metrics['baseline']:.0%}")]),
                    html.Tr([html.Td("Of wines predicted 6+, actually 6+"),
                             html.Td(f"{m.metrics['precision']:.0%}")]),
                    html.Tr([html.Td("Of wines actually 6+, correctly found"),
                             html.Td(f"{m.metrics['recall']:.0%}")]),
                ])]),
                html.H3("Cross-validated accuracy (5 splits)", className="mt-3"),
                html.Table(className="metrics", children=[html.Tbody([
                    html.Tr([html.Td(name),
                             html.Td(f"{r['mean']:.0%} ± {r['sd']:.0%}")])
                    for name, r in m.cv.items()
                ])]),
                html.P("The random forest is only slightly more accurate than "
                       "the simpler logistic regression, and the gap is smaller "
                       "than the variation between splits.",
                       className="small-note mt-2"),
                html.P("Limitation: the sliders move one measurement at a time, "
                       "but real measurements are linked (for example, alcohol "
                       "and density). The app warns when a slider is outside the "
                       "range where 98% of real wines fall.",
                       className="small-note"),
            ]),
        ]),
    ]),

    html.Footer("2024 datathon team project (team of three). "
                "Updated by Candis Wu, 2026.", className="footer"),
])

# ---- Callbacks --------------------------------------------------------------


@app.callback(Output("attr-text", "children"), Output("hist", "figure"),
              Output("box", "figure"), Input("attr", "value"))
def show_attribute(attr):
    good = m.wine.loc[m.wine["good"] == 1, attr]
    other = m.wine.loc[m.wine["good"] == 0, attr]
    text = [
        html.P(m.DESCRIPTIONS[attr]),
        html.P(["Median for wines rated 6+: ", html.B(f"{good.median():g}")]),
        html.P(["Median for wines rated below 6: ", html.B(f"{other.median():g}")]),
    ]

    hist = go.Figure()
    hist.add_histogram(x=other, name="Below 6", marker_color=GREY, opacity=0.55,
                       nbinsx=40)
    hist.add_histogram(x=good, name="6 or higher", marker_color=WINE, opacity=0.65,
                       nbinsx=40)
    style_fig(hist)
    hist.update_layout(barmode="overlay", showlegend=True,
                       legend=dict(orientation="h", y=1.12, x=0))
    hist.update_xaxes(title=attr)
    hist.update_yaxes(title="Wines")

    box = px.box(m.wine, x="quality", y=attr, color_discrete_sequence=[ROSE])
    style_fig(box)
    box.update_xaxes(title="Taster score", type="category",
                     categoryorder="category ascending")
    return text, hist, box


@app.callback(Output("result", "children"),
              [Input(f"s-{f}", "value") for f in m.FEATURES])
def predict(*values):
    # Dash passes slider values in the same order as m.FEATURES, so zip pairs
    # each value with its feature name.
    wine = dict(zip(m.FEATURES, values))
    p = m.chance_good(wine)
    likely = p >= 0.5
    unusual = m.unusual_features(wine)
    warning = None
    if unusual:
        warning = html.Div(
            "Unusual wine: " + ", ".join(unusual)
            + (" is" if len(unusual) == 1 else " are")
            + " outside the range where 98% of real wines fall, so this "
            "prediction is less reliable.",
            className="warning-note")
    return [
        html.Div(f"{p:.0%}", className="big-number",
                 style={"color": WINE if likely else GREY}),
        html.Div("Likely rated 6+" if likely else "Likely rated below 6",
                 className="result-label"),
        dbc.Progress(value=p * 100, color="danger" if likely else "secondary",
                     className="mt-2", style={"height": "8px"}),
        warning,
    ]


@app.callback([Output(f"s-{f}", "value") for f in m.FEATURES],
              Input("reset", "n_clicks"), prevent_initial_call=True)
def reset(_):
    return [m.slider_specs[f]["value"] for f in m.FEATURES]


if __name__ == "__main__":
    app.run(debug=False, port=8050)
