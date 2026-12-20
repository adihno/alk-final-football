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

## F. Our model (`app.py`, section 4)
- **Task:** predict "home win: yes / no" **before** the match (logistic regression → a probability 0-1).
- **Split by time, not at random:** train = 2021/22-2023/24 (1,140 matches), test = 2024/25 (380 matches). This is how the model would really be used: learn from the past, predict the future. A random split would mix matches of the same season into train and test.
- **Baseline:** `DummyClassifier(strategy="most_frequent")` = always "no home win" → **59.2 %**. Every model must beat it.
- **Metric:** accuracy = the share of matches where the model is right.

| Model (test season 2024/25) | Accuracy |
|---|---|
| baseline: always "no home win" | 59.2 % |
| logistic regression: form only | 59.5 % |
| logistic regression: odds only | 67.9 % |
| logistic regression: odds + form | 66.3 % |
| the bookmaker's favourite (p_home > 50 %) | 67.6 % |

→ The odds contain almost everything; the form adds nothing the bookmaker does not know. We do **not** beat the bookmaker (our hypothesis 3).

## I. Our Keras network (`keras_part.ipynb`)
- `Dense(16, relu) → Dropout(0.2) → Dense(8, relu) → Dense(1, sigmoid)`, loss `binary_crossentropy`, 100 epochs, the same inputs (odds + form, scaled with `StandardScaler`) and the **same season split** as part F.
- Test accuracy **66.8 %** vs **67.9 %** for our best scikit-learn model (logistic regression, odds only) and 66.3 % for the logistic regression with the same inputs (odds + form): practically equal (one standard error ≈ 2.4 points). The learning curve shows no overfitting (the validation loss stays flat). With 3 inputs a straight line is enough, so we prefer the simpler, explainable logistic regression.
- Keras runs on the PyTorch backend (TensorFlow does not install on Python 3.14). The notebook saves `results/keras_learning_curve.png`, `results/keras_results.json` and `results/keras_model.keras`; the website only shows them.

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
