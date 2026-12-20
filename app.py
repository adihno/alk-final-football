"""app.py - our final project website (Topic 9: Football - is there a home advantage, and can we beat the bookmaker?)

Run it on your computer with:   streamlit run app.py
The six sections are the six parts of our 10-minute presentation - we present from top to bottom.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from scipy import stats
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from tools import TEST_SEASON, current_form, load_data, season_split

st.set_page_config(page_title="Football: home advantage and the bookmaker", page_icon="⚽")

# the three feature sets we compare (section 4) - all of them are known BEFORE the match
FEATURE_SETS = {
    "odds only": ["p_home"],
    "form only": ["home_form", "away_form"],
    "odds + form": ["p_home", "home_form", "away_form"],
}
TARGET = "home_win"


@st.cache_data                          # read and clean the data ONCE, not on every click
def get_data():
    return load_data()


@st.cache_resource                      # train the models ONCE
def train_models(data):
    train, test = season_split(data)                         # old seasons -> train, the newest season -> test
    models = {}
    for name, features in FEATURE_SETS.items():
        models[name] = LogisticRegression().fit(train[features], train[TARGET])
    baseline = DummyClassifier(strategy="most_frequent").fit(train[["p_home"]], train[TARGET])   # always the most common answer
    return models, baseline, train, test


data = get_data()

st.title("⚽ Is there a home advantage - and can we beat the bookmaker?")
st.caption("Final project · Introduction to Python and ML · Team 5: Adrian, Katarzyna, Mateusz")

# ---------------------------------------------------------------- 1. the question (1 min)
st.header("1️⃣ Our question")
st.markdown("""
**Question:** Do home teams in the Premier League win more often than away teams? And can a simple model predict
a home win better than the bookmakers' odds?

**What we expected (our hypothesis, written in the README before we looked at the data):**
- Home teams win clearly more often than away teams (about 45 % home wins against about 30 % away wins).
- The home advantage is about the same in every season.
- We will **not** beat the bookmaker: the odds already contain everything that is known before the match.
""")

# ---------------------------------------------------------------- 2. the data (2 min)
st.header("2️⃣ Our data")
st.markdown(f"""
**Source:** the free CSV files of [football-data.co.uk](https://www.football-data.co.uk) - Premier League,
**{data['season'].nunique()} seasons** ({data['season'].min()} to {data['season'].max()}), one file per season, joined into one table.
**{len(data)} matches**, {data['home_team'].nunique()} different teams.

**What we had to clean (tools.py → `load_data()`):**
- 4 files → one table with a new column `season`; only the columns we need, with readable names (`FTHG` → `home_goals`).
- The dates are text in the day-first format (`13/08/2021`) → real dates, so we can sort the matches in time.
- **Odds → probabilities:** `1 / odds`. Problem: the three probabilities of a match add up to about
  **{1 + data['margin'].mean():.3f}**, not 1. The extra {data['margin'].mean():.1%} is the **bookmaker's margin** (his profit).
  We divide by the sum, so they add up to 1.
- **The form of a team** = its average points in its last 5 matches **before** the match (we never use the match itself).
""")
first_rows = data[["date", "season", "home_team", "away_team", "home_goals", "away_goals", "result",
                   "odds_home", "odds_draw", "odds_away", "p_home", "home_form", "away_form"]].head(10).copy()
first_rows["date"] = first_rows["date"].dt.strftime("%d.%m.%Y")      # show only the day, without 00:00:00
st.dataframe(first_rows)

# ---------------------------------------------------------------- 3. what the data shows (2 min)
st.header("3️⃣ What the data shows")
st.dataframe(data[["home_goals", "away_goals", "goal_diff", "p_home", "home_form", "away_form"]]
             .describe().round(2))                                   # mean, std, median (50%)...

# chart 1: how often H, D, A
shares = data["result"].value_counts(normalize=True).reindex(["H", "D", "A"]) * 100
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.bar(["home win (H)", "draw (D)", "away win (A)"], shares, color=["tab:green", "tab:gray", "tab:red"])
ax.set_xlabel("result of the match")
ax.set_ylabel("% of all matches")
ax.set_title("Results of all matches")
st.pyplot(fig)

# chart 2: home and away goals per season
goals = data.groupby("season")[["home_goals", "away_goals"]].mean()
home_wins = data.groupby("season")["home_win"].mean() * 100
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
goals.plot(kind="bar", ax=axes[0], rot=0)
axes[0].set_xlabel("season")
axes[0].set_ylabel("goals per match")
axes[0].set_title("Goals at home vs away, per season")
axes[1].bar(home_wins.index, home_wins, color="tab:green")
axes[1].set_xlabel("season")
axes[1].set_ylabel("% home wins")
axes[1].set_title("Home wins per season")
st.pyplot(fig)

# chart 3: changes with a widget - the goal difference in one season
season = st.selectbox("Choose a season", sorted(data["season"].unique()))
one_season = data[data["season"] == season]
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.hist(one_season["goal_diff"], bins=range(-7, 9), color="tab:blue", edgecolor="white", align="left")
ax.axvline(one_season["goal_diff"].mean(), color="black", linestyle="--", label=f"mean {one_season['goal_diff'].mean():+.2f}")
ax.set_xlabel("goal difference (home goals - away goals)")
ax.set_ylabel("number of matches")
ax.set_title(f"Goal difference in {season}")
ax.legend()
st.pyplot(fig)

# test 1: chi-square - are H, D and A equally likely?
counts = data["result"].value_counts().reindex(["H", "D", "A"])
chi = stats.chisquare(counts)                                      # expected: the same number of H, D and A
# test 2: paired t-test - home goals vs away goals in the SAME match
paired = stats.ttest_rel(data["home_goals"], data["away_goals"])
# test 3: chi-square - is the share of home wins the same in every season?
season_table = pd.crosstab(data["season"], data["home_win"])      # rows: seasons, columns: home win no / yes
by_season = stats.chi2_contingency(season_table)

# the answers in one plain sentence: p < 0.05 -> we reject H0
if paired.pvalue < 0.05:
    goals_answer = "Home teams score significantly more goals."
else:
    goals_answer = "We cannot say that home teams score more goals."
if by_season.pvalue < 0.05:
    season_answer = "The home advantage really changes from season to season."
else:
    season_answer = "The differences between the seasons could be chance - one season is only 380 matches."
season_list = ", ".join(f"{s} {v:.1f} %" for s, v in home_wins.items())    # "2021/22 42.9 %, 2022/23 48.4 %, ..."

st.markdown(f"""
**Test 1 - chi-square.** H₀: home wins, draws and away wins are equally likely (1/3 each).
Counts: H = {counts['H']}, D = {counts['D']}, A = {counts['A']}. p-value = **{chi.pvalue:.2g}**.
→ The three results are **not** equally likely: home wins are clearly the most common.

**Test 2 - paired t-test** (the home and the away goals of the SAME match belong together).
H₀: on average home teams score as many goals as away teams.
Home: {data['home_goals'].mean():.2f} goals, away: {data['away_goals'].mean():.2f} goals per match. p-value = **{paired.pvalue:.2g}**.
→ {goals_answer}

**Test 3 - chi-square, the seasons.** H₀: the share of home wins is the same in every season.
Home wins per season: {season_list}. p-value = **{by_season.pvalue:.3f}**.
→ {season_answer}
""")

# ---------------------------------------------------------------- 4. our model (2 min)
st.header("4️⃣ Our model")
models, baseline, train, test = train_models(data)
st.markdown(f"""
**The task:** predict "home win: yes / no" **before** the match. **Logistic regression** gives a probability between 0 and 1.
**The split - by time, not at random:** train = the old seasons ({len(train)} matches), test = the newest season
{TEST_SEASON} ({len(test)} matches). That is how we would really use it: learn from the past, predict the future.
**Never** shots or cards: they are only known **after** the match.
""")

# the accuracy of every model on the test season, computed ONCE and used in the table and in the text below
# (the DummyClassifier ignores its input column - it always answers the most common class of the training data)
acc_baseline = accuracy_score(test[TARGET], baseline.predict(test[["p_home"]]))
acc = {}
for name, features in FEATURE_SETS.items():
    acc[name] = accuracy_score(test[TARGET], models[name].predict(test[features]))
bookmaker_guess = (test["p_home"] > 0.5).astype(int)              # the bookmaker's favourite: home win if p_home > 50 %
acc_bookmaker = accuracy_score(test[TARGET], bookmaker_guess)

rows = [{"model": "baseline: always the most common answer", "accuracy on the test season": acc_baseline}]
for name in FEATURE_SETS:
    rows.append({"model": f"logistic regression: {name}", "accuracy on the test season": acc[name]})
rows.append({"model": "the bookmaker: home win if p_home > 50 %", "accuracy on the test season": acc_bookmaker})
table = pd.DataFrame(rows)
table["accuracy on the test season"] = (table["accuracy on the test season"] * 100).round(1).astype(str) + " %"
st.table(table)

# can we make money? we bet 1 £ on a home win whenever our model thinks the home team is 5 points more likely
# to win than the bookmaker thinks ("a value bet").
# We use the "odds + form" model: the "odds only" model only repeats the bookmaker, so only the form can find "value".
best = models["odds + form"]
p_model = best.predict_proba(test[FEATURE_SETS["odds + form"]])[:, 1]         # column 1 = the probability of "home win"
bets = test[p_model > test["p_home"] + 0.05]                                    # the matches where we bet
winnings = ((bets["odds_home"] - 1) * bets["home_win"]).sum()    # a won bet (home_win = 1) pays odds - 1
losses = (1 - bets["home_win"]).sum()                            # a lost bet (home_win = 0) costs our 1 £
profit = winnings - losses
c1, c2, c3 = st.columns(3)
c1.metric("Value bets in the test season", len(bets))
c2.metric("Profit (1 £ per bet)", f"{profit:+.1f} £")
c3.metric("Return per bet", f"{profit / len(bets):+.1%}" if len(bets) else "-")

# the sentences for the text below
form_change = abs(acc["odds + form"] - acc["odds only"]) * 100           # in percentage points
if acc["odds + form"] > acc["odds only"]:
    form_sentence = f"helps by\n  {form_change:.1f} points "
else:
    form_sentence = f"does not help - it is even\n  {form_change:.1f} points worse"
if profit < 0:
    betting_sentence = "We lost money"
else:
    betting_sentence = "We won a little, but with so few bets this can be luck"
st.markdown(f"""
**Accuracy** = the share of matches where the model said the right thing (home win yes / no).
The baseline always gives the most common answer of the training seasons - every model must beat it.
- The odds alone: **{acc['odds only']:.1%}**, the form alone: **{acc['form only']:.1%}** → the odds know more than the form.
- Odds + form: **{acc['odds + form']:.1%}** → adding the form {form_sentence}: the bookmaker already knows the form.
- The bookmaker's favourite (home win if p_home > 50 %): **{acc_bookmaker:.1%}** - our best model is not clearly better.
- **Betting:** {len(bets)} "value bets" (our model more optimistic than the bookmaker by 5+ points): profit **{profit:+.1f} £**.
  {betting_sentence}: the bookmaker keeps a margin of about
  {data['margin'].mean():.0%} on every bet, and our model knows nothing that he does not know.
""")

st.subheader("Our Keras network (part I)")
results_file = Path("results/keras_results.json")                # made by keras_part.ipynb on our computer
if results_file.exists():
    keras_results = json.loads(results_file.read_text())
    metric = keras_results["metric"]
    col1, col2 = st.columns(2)
    col1.metric(f"Keras network: {metric}", f"{keras_results['keras_score']:.1%}")
    col2.metric(f"{keras_results['sklearn_model']}: {metric}", f"{keras_results['sklearn_score']:.1%}")
    st.caption(f"Network: {keras_results['network']} · {keras_results['epochs']} epochs · trained in keras_part.ipynb")
    st.image("results/keras_learning_curve.png")
    st.markdown(keras_results.get("comment", ""))
else:
    st.warning("No Keras results yet: run keras_part.ipynb - it saves results/keras_results.json and the learning curve.")

# ---------------------------------------------------------------- 5. try it yourself (1.5 min)
st.header("5️⃣ Try it yourself")
teams = sorted(data.loc[data["season"] == TEST_SEASON, "home_team"].unique())
col1, col2 = st.columns(2)
home = col1.selectbox("Home team", teams, index=0)
away = col2.selectbox("Away team", teams, index=1)
home_form = current_form(data, home)
away_form = current_form(data, away)
col1.write(f"Form of {home}: **{home_form:.1f}** points per match (last 5 matches)")
col2.write(f"Form of {away}: **{away_form:.1f}** points per match (last 5 matches)")

st.write("The bookmaker's odds for this match (from any betting website):")
o1, o2, o3 = st.columns(3)
odds_home = o1.number_input("home win", min_value=1.01, value=2.10, step=0.05)
odds_draw = o2.number_input("draw", min_value=1.01, value=3.40, step=0.05)
odds_away = o3.number_input("away win", min_value=1.01, value=3.60, step=0.05)
total = 1 / odds_home + 1 / odds_draw + 1 / odds_away
p_home = (1 / odds_home) / total                                   # the same cleaning as in tools.py

if home == away:
    st.error("Choose two different teams.")
else:
    match = pd.DataFrame({"p_home": [p_home], "home_form": [home_form], "away_form": [away_form]})   # ONE row, same columns
    p_form = models["form only"].predict_proba(match[FEATURE_SETS["form only"]])[0, 1]
    p_both = models["odds + form"].predict_proba(match[FEATURE_SETS["odds + form"]])[0, 1]
    r1, r2, r3 = st.columns(3)
    r1.metric("The bookmaker says", f"{p_home:.0%}")
    r2.metric("Our model (form only)", f"{p_form:.0%}")
    r3.metric("Our model (odds + form)", f"{p_both:.0%}")
    if p_both > p_home + 0.05:
        st.success("Our model is more optimistic than the bookmaker → by our rule this would be a 'value bet' on the home team.")
    else:
        st.info("Our model does not see a better chance than the bookmaker → no bet.")
    st.caption("A school project, not betting advice. Gambling can be addictive.")

# ---------------------------------------------------------------- 6. is our result real? (1.5 min)
st.header("6️⃣ Is our result real?")
st.markdown(f"""
- **Limitations of our data:** one league, {data['season'].nunique()} seasons, the odds of one bookmaker (Bet365, the closing
  odds can differ). Only {len(test)} matches in the test season - one standard error of an accuracy of 50 % is about
  {((0.5 * 0.5 / len(test)) ** 0.5) * 100:.1f} percentage points, so small differences between the models can be luck.
- **Limitations of our model:** the form is a rough number (the last 5 matches, all opponents count the same);
  no injuries, no transfers, no information about the players.
- **What surprised us:** the form of the teams alone is hardly better than always saying "no home win"
  ({acc['form only']:.1%} vs {acc_baseline:.1%}), and the newest season had the fewest home wins
  ({home_wins.iloc[-1]:.1f} %).
- **What the AI got wrong (and how we noticed):** the AI wrote our Keras notebook for TensorFlow, but TensorFlow does not work on Python 3.14 - we noticed it when the first cell crashed with "No module named 'tensorflow'", and we switched Keras to the PyTorch backend (one line before "import keras").
- **With more time we would:** add more leagues and seasons, use the odds of several bookmakers, and test the betting rule on many seasons.
""")
