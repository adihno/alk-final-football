# ⚽ Football: is there a home advantage, and can we beat the bookmaker?

Final project · Introduction to Python and Machine Learning · Kozminski University · **Team 5** (Topic 9)

🌐 **Website:** [football-home-advantage.streamlit.app](https://football-home-advantage.streamlit.app/)

## A. Our question and our hypothesis
**Question:** Do home teams in the Premier League win more often than away teams? Can a simple model predict a home win
better than the bookmakers' odds?

**Our hypothesis (written before we analysed the data):**
1. Home teams win clearly more often than away teams (about 45 % home wins against about 30 % away wins).
2. The home advantage is about the same in every season.
3. We will **not** beat the bookmaker: the odds already contain everything that is known before a match
   (the form of the teams, injuries...), and the bookmaker keeps a margin of about 5 %.

## B. Our data
- **Source:** the free CSV files of [football-data.co.uk](https://www.football-data.co.uk/englandm.php), English Premier League
  (`E0.csv`), 4 seasons: 2021/22, 2022/23, 2023/24, 2024/25 → `data/E0_2122.csv` ... `data/E0_2425.csv`.
- **How we collected it:** downloaded one file per season and renamed it after the season (all files are called `E0.csv`
  on the website). The meaning of the columns is in the website's notes file (`notes.txt`).
- **Rows:** one row = one match, 380 matches per season → 1,520 matches. Train = the 3 older seasons (1,140 matches), test = the newest season 2024/25 (380 matches).

## C. Cleaning (`tools.py` → `load_data()`)
1. The 4 files are joined into one table with a new column `season`.
2. Only the columns we need, renamed: `FTHG` → `home_goals`, `FTAG` → `away_goals`, `FTR` → `result`, `B365H/D/A` → the odds.
3. Empty rows and matches without odds are removed; impossible odds (≤ 1) are removed.
4. The dates are text in the day-first format → real dates.
5. New columns: `goal_diff`, `home_win` (1/0), the probabilities from the odds (`1 / odds`, divided by their sum to remove
   the bookmaker's margin), and the **form** of both teams = the average points in their last 5 matches **before** the match.
6. We never use information from after the match (shots, cards, half-time score) to predict that match.

## The files
| File | What it is |
|---|---|
| `app.py` | our website (Streamlit) |
| `tools.py` | `load_data()` and our helper functions |
| `keras_part.ipynb` | part I: our Keras network (runs on our computer only) |
| `data/` | the 4 raw CSV files |
| `results/` | made by `keras_part.ipynb`: the learning curve, the scores, the network |

Run locally: `pip install -r requirements.txt`, then `streamlit run app.py`.

## Who did what
| Name | Contribution |
|---|---|
| Adrian | Website (app.py), data cleaning and the form calculation (tools.py), statistical tests |
| Katarzyna | Data: downloading and checking the 4 seasons, charts |
| Mateusz | Models (part F): the 3 logistic regressions (odds only, form only, odds + form), the baseline and the season split; the Keras network and its learning curve (part I, `keras_part.ipynb`) |
