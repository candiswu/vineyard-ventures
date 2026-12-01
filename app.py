"""Vineyard Ventures: a quick quality check for red wine batches.

Who it's for: small winemakers and quality-control staff who have a batch's
lab results and want to know (1) whether tasters are likely to rate it 6 or
higher, and (2) which measurements are linked to higher ratings.

Run with:  python app.py   then open http://127.0.0.1:8050
"""
import math

import dash
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from dash import Input, Output, dcc, html

import model as m

WINE = "#7A1F2B"
GREY = "#9A9A9A"
FONT = dict(family="-apple-system, Helvetica Neue, Arial, sans-serif", size=12,
            color="#2B2B2B")

UNITS = {
    "fixed acidity": "g/L", "volatile acidity": "g/L", "citric acid": "g/L",
    "residual sugar": "g/L", "chlorides": "g/L", "free sulfur dioxide": "mg/L",
    "total sulfur dioxide": "mg/L", "density": "g/mL", "pH": "",
    "sulphates": "g/L", "alcohol": "% vol",
}

# The 4 measurements the model relies on most are shown first; the rest are
# tucked away and start at a typical value.
TOP = list(m.importance.sort_values(ascending=False).index[:4])
REST = [f for f in m.FEATURES if f not in TOP]

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP],
                title="Vineyard Ventures")


def style_fig(fig, height=300):
    fig.update_layout(height=height, margin=dict(l=50, r=20, t=10, b=40),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=FONT, showlegend=False)
    fig.update_xaxes(gridcolor="#EEE6DF", zeroline=False)
    fig.update_yaxes(gridcolor="#EEE6DF", zeroline=False)
    return fig


def label(feature):
    return f"{feature} ({UNITS[feature]})" if UNITS[feature] else feature


def round_step(lo, hi):
    """A round step size (like 0.01 or 1) giving about 100 steps or more."""
    return 10 ** math.floor(math.log10((hi - lo) / 100))


def slider(feature):
    s = m.slider_specs[feature]
    return html.Div(className="slider-block", children=[
        html.Label(label(feature)),
        dcc.Slider(id=f"s-{feature}", min=s["min"], max=s["max"], value=s["value"],
                   step=round_step(s["min"], s["max"]),
                   marks={s["min"]: f"{s['min']:g}", s["max"]: f"{s['max']:g}"},
                   tooltip={"placement": "top"}),
    ])


top = m.importance.sort_values()
importance_fig = style_fig(go.Figure(go.Bar(
    x=top.values, y=top.index, orientation="h",
    marker_color=[WINE if f in TOP else "#D9C3C5" for f in top.index],
    hovertemplate="%{y}: %{x:.2f}<extra></extra>")), height=330)
importance_fig.update_xaxes(title="How much the model relies on it")

# ---- Layout -----------------------------------------------------------------

app.layout = dbc.Container(fluid=True, className="page", children=[
    html.Header(className="header", children=[
        html.H1("Vineyard Ventures"),
        html.P(className="lede", children=[
            "A quick check for ", html.B("winemakers and quality-control staff"),
            ": enter a red wine's lab results to see whether tasters are likely "
            "to rate it 6 or higher out of 10, and which measurements are linked "
            "to higher ratings."]),
        html.P(f"Based on {len(m.wine):,} Portuguese red wines rated by expert "
               "tasters. A screening aid, not a replacement for tasting.",
               className="small-note"),
    ]),

    # 1. Check a batch -------------------------------------------------------
    html.H2("1. Check a batch"),
    dbc.Row(className="g-3", children=[
        dbc.Col(md=7, children=[
            html.Div(className="panel", children=[
                html.P("Start from a typical wine and set the measurements that "
                       "matter most. Drag a slider, or type a value in its box and press Tab.",
                       className="small-note"),
                dbc.Row([dbc.Col(slider(f), md=6) for f in TOP]),
                html.Details(className="more", children=[
                    html.Summary(f"More measurements ({len(REST)}, set to typical "
                                 "values)"),
                    dbc.Row([dbc.Col(slider(f), md=6) for f in REST],
                            className="mt-2"),
                ]),
                dbc.Button("Reset to typical wine", id="reset", size="sm",
                           outline=True, color="secondary", className="mt-2"),
            ])
        ]),
        dbc.Col(md=5, children=[
            html.Div(className="panel result fill", children=[
                html.H3("Chance tasters rate it 6 or higher"),
                html.Div(id="result"),
            ]),
        ]),
    ]),

    # 2. What separates higher-rated wines -----------------------------------
    html.H2("2. What separates higher-rated wines"),
    dbc.Row(className="g-3", children=[
        dbc.Col(md=5, children=[
            html.Div(className="panel fill", children=[
                html.H3("Measurements the model relies on most"),
                dcc.Graph(figure=importance_fig, config={"displayModeBar": False}),
            ])
        ]),
        dbc.Col(md=7, children=[
            html.Div(className="panel fill", children=[
                dbc.Row([
                    dbc.Col(html.H3("Compare one measurement"), width="auto"),
                    dbc.Col(dcc.Dropdown(id="attr", options=m.FEATURES,
                                         value="alcohol", clearable=False)),
                ], align="center"),
                html.Div(id="attr-text", className="mt-2"),
                dcc.Graph(id="hist", config={"displayModeBar": False}),
            ])
        ]),
    ]),

    # 3. How much to trust this ----------------------------------------------
    html.H2("3. How much to trust this"),
    html.Div(className="panel", children=[
        dbc.Row([
            dbc.Col(md=4, children=[
                html.Div(f"{m.metrics['accuracy']:.0%}", className="stat"),
                html.P(f"of test wines classified correctly, compared with "
                       f"{m.metrics['baseline']:.0%} by always guessing the more "
                       "common group."),
            ]),
            dbc.Col(md=4, children=[
                html.Div(f"{m.cv['Random forest']['mean']:.0%} ± "
                         f"{m.cv['Random forest']['sd']:.0%}", className="stat"),
                html.P("average accuracy across 5 different train/test splits. "
                       "A simpler logistic regression gets "
                       f"{m.cv['Logistic regression']['mean']:.0%}, so the "
                       "random forest is only slightly better."),
            ]),
            dbc.Col(md=4, children=[
                html.H3("Keep in mind"),
                html.Ul(className="small-list", children=[
                    html.Li("Taster scores are subjective."),
                    html.Li("All wines are one style (Portuguese Vinho Verde)."),
                    html.Li("Real measurements are linked (alcohol and density), "
                            "so extreme or unusual combinations are less "
                            "reliable. The app warns about extreme values."),
                ]),
            ]),
        ]),
        html.P(f"Data: UCI Wine Quality dataset (Cortez et al., 2009), "
               f"{m.n_duplicates} duplicate rows removed. Model: random forest, "
               f"trained on {m.metrics['n_train']:,} wines, tested on "
               f"{m.metrics['n_test']} it never saw.", className="small-note mb-0"),
    ]),

    html.Footer("2024 datathon team project (team of three, finalist). "
                "Updated by Candis Wu, 2026.", className="footer"),
])

# ---- Callbacks --------------------------------------------------------------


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
        html.Div("Likely rated 6 or higher" if likely else "Likely rated below 6",
                 className="result-label"),
        dbc.Progress(value=p * 100, color="danger" if likely else "secondary",
                     className="mt-2", style={"height": "8px"}),
        warning,
    ]


@app.callback([Output(f"s-{f}", "value") for f in m.FEATURES],
              Input("reset", "n_clicks"), prevent_initial_call=True)
def reset(_):
    return [m.slider_specs[f]["value"] for f in m.FEATURES]


@app.callback(Output("attr-text", "children"), Output("hist", "figure"),
              Input("attr", "value"))
def compare(attr):
    good = m.wine.loc[m.wine["good"] == 1, attr]
    other = m.wine.loc[m.wine["good"] == 0, attr]
    text = [
        html.P(m.DESCRIPTIONS[attr], className="mb-1"),
        html.P(["Typical value (median): ", html.B(f"{good.median():g}"),
                " for wines rated 6+, ", html.B(f"{other.median():g}"),
                " for wines rated below 6."], className="mb-0"),
    ]
    hist = go.Figure()
    hist.add_histogram(x=other, name="Rated below 6", marker_color=GREY,
                       opacity=0.55, nbinsx=40)
    hist.add_histogram(x=good, name="Rated 6 or higher", marker_color=WINE,
                       opacity=0.65, nbinsx=40)
    style_fig(hist, height=250)
    hist.update_layout(barmode="overlay", showlegend=True,
                       legend=dict(orientation="h", y=1.15, x=0))
    hist.update_xaxes(title=label(attr))
    hist.update_yaxes(title="Wines")
    return text, hist


if __name__ == "__main__":
    app.run(debug=False, port=8050)
