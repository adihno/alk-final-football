"""tools.py - our data and helper functions (Topic 9: Football - home advantage and the bookmaker).

The data: Premier League results of 4 seasons from football-data.co.uk (one CSV file per season, folder data/).
app.py and keras_part.ipynb both use load_data(), so the website and the notebook have exactly the same data.
"""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"      # the folder data/ next to this file (works on every computer and on the server)

# one file per season - the files are named after the season, e.g. E0_2122.csv = season 2021/22
SEASON_FILES = {
    "2021/22": DATA / "E0_2122.csv",
    "2022/23": DATA / "E0_2223.csv",
    "2023/24": DATA / "E0_2324.csv",
    "2024/25": DATA / "E0_2425.csv",       # the newest season = our TEST data
}
TEST_SEASON = "2024/25"

# the columns we need (the meaning is in the "notes" file of football-data.co.uk)
COLUMNS = {
    "Date": "date",
    "HomeTeam": "home_team",
    "AwayTeam": "away_team",
    "FTHG": "home_goals",      # Full Time Home Goals
    "FTAG": "away_goals",      # Full Time Away Goals
    "FTR": "result",           # Full Time Result: H = home win, D = draw, A = away win
    "HS": "home_shots",        # shots - only known AFTER the match, so we never use them in the model!
    "AS": "away_shots",
    "B365H": "odds_home",      # the odds of the bookmaker Bet365 for a home win, a draw and an away win
    "B365D": "odds_draw",
    "B365A": "odds_away",
}

START_FORM = 1.3       # points per match for a team that has not played yet this season (about the league average)


def load_raw():
    """Read the season files and glue them into one table (no cleaning yet)."""
    tables = []
    for season, path in SEASON_FILES.items():
        table = pd.read_csv(path, encoding="latin-1", usecols=list(COLUMNS))   # only our columns (the files have 100+); latin-1: special characters
        table = table.assign(season=season)                 # a new column: which season every match is from
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def points(goals_for, goals_against):
    """Points for one team in one match: win = 3, draw = 1, loss = 0."""
    if goals_for > goals_against:
        return 3
    if goals_for == goals_against:
        return 1
    return 0


def average_of_last_5(points_list):
    """The average points of the last 5 matches in the list. Empty list (no match played yet) -> START_FORM."""
    last_5 = points_list[-5:]              # the last 5 elements (fewer at the start of the season)
    if len(last_5) == 0:
        return START_FORM
    return sum(last_5) / len(last_5)


def add_form(data):
    """Add home_form and away_form: the average points of each team in its LAST 5 matches BEFORE this match.

    We go through the matches in the order they were played. For every match we FIRST read the form of the two teams
    (only older matches are in the list) and only THEN add this match's points to the list - so the form never
    contains the match we want to predict (no information from the future).
    The list starts empty in every season (new season = new squads, promoted teams).
    """
    data = data.sort_values("date").reset_index(drop=True)
    home_form = []
    away_form = []
    last_points = {}                                   # {(season, team): [points of its matches so far]}
    for _, match in data.iterrows():
        home_key = (match["season"], match["home_team"])
        away_key = (match["season"], match["away_team"])
        home_list = last_points.get(home_key, [])
        away_list = last_points.get(away_key, [])

        # 1. the form BEFORE the match: the mean of the last 5 matches (or START_FORM if the team has not played yet)
        home_form.append(average_of_last_5(home_list))
        away_form.append(average_of_last_5(away_list))

        # 2. only now: add the result of THIS match for both teams
        last_points[home_key] = home_list + [points(match["home_goals"], match["away_goals"])]
        last_points[away_key] = away_list + [points(match["away_goals"], match["home_goals"])]

    data["home_form"] = home_form
    data["away_form"] = away_form
    data["form_diff"] = data["home_form"] - data["away_form"]       # positive = the home team is in better form
    return data


def load_data():
    """Read the raw files, clean them and return one table: one row = one match."""
    data = load_raw()

    # 1. keep only the columns we need and give them readable names
    data = data[list(COLUMNS) + ["season"]].rename(columns=COLUMNS)

    # 2. remove empty rows (some files end with empty lines) and matches without odds
    data = data.dropna(subset=["home_team", "result", "odds_home", "odds_draw", "odds_away"])

    # 3. text -> a real date. The files write the day first: 13/08/2021 (some old seasons: 13/08/21)
    data["date"] = pd.to_datetime(data["date"], dayfirst=True, format="mixed")

    # 4. the goals are whole numbers
    data["home_goals"] = data["home_goals"].astype(int)
    data["away_goals"] = data["away_goals"].astype(int)

    # 5. remove impossible odds (an odd must be bigger than 1, otherwise you can't win anything)
    data = data[(data["odds_home"] > 1) & (data["odds_draw"] > 1) & (data["odds_away"] > 1)]

    # 6. new columns
    data["goal_diff"] = data["home_goals"] - data["away_goals"]          # positive = the home team scored more
    data["home_win"] = (data["result"] == "H").astype(int)               # 1 = home win, 0 = draw or away win

    # 7. the probabilities from the odds: 1 / odds. They add up to MORE than 1 (about 1.05): the extra 5 %
    #    is the bookmaker's margin. Dividing by the sum makes them add up to exactly 1 ("fair" probabilities).
    total = 1 / data["odds_home"] + 1 / data["odds_draw"] + 1 / data["odds_away"]
    data["margin"] = total - 1
    data["p_home"] = (1 / data["odds_home"]) / total
    data["p_draw"] = (1 / data["odds_draw"]) / total
    data["p_away"] = (1 / data["odds_away"]) / total

    # 8. the form of both teams before the match (see add_form)
    data = add_form(data)
    return data


def season_split(data):
    """Train = the old seasons, test = the newest season (TEST_SEASON). Returns (train, test)."""
    train = data[data["season"] != TEST_SEASON]
    test = data[data["season"] == TEST_SEASON]
    return train, test


def current_form(data, team):
    """The average points of a team in its last 5 matches in the data (for the 'Try it yourself' widget)."""
    newest = data[data["season"] == data["season"].max()]
    matches = newest[(newest["home_team"] == team) | (newest["away_team"] == team)].sort_values("date").tail(5)
    if len(matches) == 0:
        return START_FORM
    total = 0
    for _, m in matches.iterrows():
        if m["home_team"] == team:
            total += points(m["home_goals"], m["away_goals"])
        else:
            total += points(m["away_goals"], m["home_goals"])
    return total / len(matches)
