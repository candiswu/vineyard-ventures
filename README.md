# Vineyard Ventures

An interactive Python dashboard (Dash, Plotly, scikit-learn) for exploring
the lab measurements of Portuguese red wines and predicting whether tasters
would rate a wine 6 or higher out of 10.

![Vineyard Ventures dashboard](docs/screenshot.png)

## The question

Can a wine's chemistry, such as alcohol, acidity and sulphates, predict how
tasters rate it? And which measurements matter most?

## What you can do

- **Explore a measurement:** pick one, such as alcohol, and compare wines
  rated 6+ with wines rated below 6, plus its spread at each taster score.
- **Predict a wine:** sliders start at a typical wine (the median of each
  measurement). Move them to see how the predicted chance changes.
- **Check the model:** see test accuracy next to a simple baseline,
  cross-validated accuracy for the random forest and a simpler logistic
  regression, and which measurements the model relies on most.
- **Get a warning** when a slider is outside the range where 98% of real
  wines fall.

For example: starting from the typical wine (67% chance of 6+), raise
**alcohol** from 10.2% to 13% and the chance rises to about 83%. Raise
**volatile acidity** to 1.2 g/L instead and it drops below 50%.

## Run it

Requires Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:8050.

| File | What it does |
|---|---|
| `model.py` | Loads and cleans the data, trains and tests the model (runs once at startup) |
| `app.py` | Layout and callbacks (what happens when you use a dropdown or slider) |
| `assets/style.css` | Styling |

## Data

[Wine Quality dataset](https://archive.ics.uci.edu/dataset/186/wine+quality),
red wines (`data/winequality-red.csv`), from the UCI Machine Learning
Repository, licensed CC BY 4.0. Citation: P. Cortez, A. Cerdeira, F. Almeida,
T. Matos and J. Reis. *Modeling wine preferences by data mining from
physicochemical properties.* Decision Support Systems, 47(4):547-553, 2009.

1,599 wines, 11 lab measurements, and a taster score from 0 to 10 (the
median of at least three expert ratings).

## One analytical choice

The original question was "good vs. bad" wine. I define **good as a taster
score of 6 or higher**, which splits the data roughly in half (53% good). A
stricter cutoff of 7+ makes only 14% of wines good. Then a model can reach
86% accuracy just by always guessing "not good," so a high accuracy number
says very little. With the 6+ cutoff, the model's **76% test accuracy**
compares against a **53% baseline**. Across 5 cross-validation splits the
random forest averages **75% ± 2%** and a logistic regression **74% ± 2%**,
so the more complex model is only slightly better.

## One limitation

The sliders change one measurement at a time, but real measurements move
together (for example, more alcohol means lower density). Unusual values
are outside what the model learned from, so the app warns when a slider
leaves the range where 98% of real wines fall. It can't catch unrealistic
combinations of values that are each normal on their own. The taster score is also subjective, and the data
covers one wine style from one region.

## Credits

Original version: a team project at the SingleStore x Data Science UCSB x
Coders SB Datathon (January 2024), built by a team of three, including me
as project lead. It advanced to the finals.

### 2026 updates by Candis Wu

The first commit in this repository is the original datathon version.
Changes since then:

- **Fixed reproducibility:** the app now runs on current Dash, loads the
  data from the repository instead of a URL, and pins its dependencies.
- **Train once, with a fixed seed:** the original retrained the model and
  re-downloaded the data on every slider move, so the same inputs could give
  different answers.
- **Realistic defaults:** sliders start at the median wine, not the middle
  of each range (which put five measurements above the 98th percentile).
- **Honest evaluation:** removed 240 duplicate rows so no wine is in both the
  training and test data. The app now reports test accuracy against a
  baseline, with precision and recall, plus 5-fold cross-validation
  comparing the random forest with logistic regression.
- **Unusual-wine warning** when a slider leaves the typical range.
- **One model throughout:** the importance chart now comes from the same
  model that makes predictions. The original used a different model.
- **Accurate descriptions:** replaced claims the data didn't support with
  short definitions and units, plus medians for each group.
- **Redesigned the layout,** split the code into model and app files, and
  removed unused code.
