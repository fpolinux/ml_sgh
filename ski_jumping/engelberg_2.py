"""
=====================================================================
 Men's Ski Jumping World Cup, Engelberg (SUI), 20 December 2026
 Forecast of the top 5 
 Gemini Optimised
=====================================================================

1. TEAM NICKNAME
   <<TEAM NICKNAME HERE>>

2. TEAM MEMBERS
   <<Name 1>>
   <<Name 2>>

3. FORECAST (top 5, Engelberg, 20 Dec 2026)
   Printed at the end of this script and pasted here once final.
   1. <<to be filled>>
   2. <<to be filled>>
   3. <<to be filled>>
   4. <<to be filled>>
   5. <<to be filled>>

4. METHOD
   Data: official FIS results (fis-ski.com) for every men's individual
   World Cup competition from the 2022/23 season up to the latest
   completed competition (top 30 of each race, i.e. everyone who scored
   World Cup points). Files in ./data:
       races.csv     one row per competition (id, season, date, venue, hill type)
       results.csv   rank of each jumper in each competition (top 30)
       athletes.csv  FIS code, name, year of birth, nation

   Target: World Cup points a jumper scores in a competition
   (100, 80, 60, 50, 45, ... , 1 for places 1 to 30, 0 otherwise).

   Model: LASSO linear regression (sklearn LassoCV). Every row is one
   jumper before one competition, and every feature uses only results
   from BEFORE that competition (and only from the jumper's World Cup
   debut onward, for active jumpers), so there is no look-ahead:
       form_last3      mean WC points in his last 3 competitions
       form_last5      mean WC points in his last 5 competitions
       form_last10     mean WC points in his last 10 competitions
       season_avg      mean WC points per competition so far this season
       prev_season_avg mean WC points per competition last season
       top5_rate10     share of his last 10 competitions finished in the top 5
       large_form5     mean WC points in his last 5 large-hill competitions
       venue_avg       mean WC points in past competitions at this same venue
       venue_starts    number of past top-30 results at this venue
       age             age in years on the day of the competition
       last_points     WC points in his most recent competition
   LASSO (L1 penalty) shrinks weak or redundant features to exactly
   zero, so it also works as feature selection. The penalty alpha is
   chosen by 5-fold time-series cross validation grouped by race.
   Features are standardised with a StandardScaler fitted on the
   training data only and then applied to both training and test data.

   Validation: time-based split as in class. The model is trained on
   the 2022/23 to 2024/25 seasons and tested on 2025/26 and 2026/27.
   For every test competition we take the 5 jumpers with the highest
   predicted points and score them with the assignment's rule (2 points
   for the exact place, 1 point for a top-5 jumper in the wrong place,
   max 10). We compare with a naive baseline that ranks by form_last5.

   Forecast: the model is refitted on all competitions and applied to
   every jumper who has scored World Cup points this season. The five
   highest predicted scores give the predicted order.

5. CODE
   Requirements: python 3, pandas, numpy, scikit-learn.
   Run:  python engelberg_forecast.py   (from this folder)
=====================================================================
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parent / "data"
TARGET_VENUE = "Engelberg (SUI)"
TARGET_DATE = pd.Timestamp("2026-12-20")
TARGET_SEASON = 2027          # FIS labels a season by the year it ends
TEST_FROM_SEASON = 2026       # validation: train < 2026, test >= 2026
RANDOM_STATE = 42

WC_POINTS = [100, 80, 60, 50, 45, 40, 36, 32, 29, 26, 24, 22, 20, 18, 16,
             15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]

FEATURES = ["form_last3", "form_last5", "form_last10", "season_avg",
            "prev_season_avg", "top5_rate10", "large_form5", "venue_avg",
            "venue_starts", "age", "last_points"]


# ------------------------------------------------------------------
# 1. Load data
# ------------------------------------------------------------------
def load_data():
    races = pd.read_csv(DATA / "races.csv", parse_dates=["date"])
    results = pd.read_csv(DATA / "results.csv")
    athletes = pd.read_csv(DATA / "athletes.csv")
    results["points"] = results["rank"].apply(lambda r: WC_POINTS[r - 1] if r <= 30 else 0)
    races = races.sort_values(["date", "raceid"]).reset_index(drop=True)
    return races, results, athletes


# ------------------------------------------------------------------
# 2. Feature engineering
# ------------------------------------------------------------------
def build_history(races, results, athletes):
    """Full grid from each athlete's first World Cup points onward,
    with 0 points when outside the top 30."""
    grid = races.assign(key=1).merge(athletes[["fiscode"]].assign(key=1), on="key").drop(columns="key")
    grid = grid.merge(results[["raceid", "fiscode", "rank", "points"]], on=["raceid", "fiscode"], how="left")
    grid["points"] = grid["points"].fillna(0)
    grid["scored"] = grid["rank"].notna()
    grid = grid.sort_values(["fiscode", "date", "raceid"]).reset_index(drop=True)
    # Drop pre-debut rows so rolling averages are not padded with zeros
    grid["ever_scored"] = grid.groupby("fiscode")["scored"].cummax()
    return grid[grid["ever_scored"]].reset_index(drop=True)


def features_for(hist, race_row, born_map, active_only=True):
    """Features for every athlete before a given race, using only earlier races."""
    past = hist[hist["date"] < race_row["date"]]
    feats = []
    for fis, g in past.groupby("fiscode"):
        # Exclude retired/long-inactive jumpers (no top-30 finish in current or previous season)
        if active_only and not g[g["season"] >= race_row["season"] - 1]["scored"].any():
            continue
        pts = g["points"].to_numpy()
        season = g[g["season"] == race_row["season"]]
        prev = g[g["season"] == race_row["season"] - 1]
        large = g[g["hill"].astype(str).str.strip().str.lower() == "large"]["points"].to_numpy()
        venue = g[(g["venue"] == race_row["venue"]) & g["scored"]]
        venue_all = g[g["venue"] == race_row["venue"]]
        feats.append({
            "fiscode": fis,
            "form_last3": pts[-3:].mean(),
            "form_last5": pts[-5:].mean(),
            "form_last10": pts[-10:].mean(),
            "season_avg": season["points"].mean() if len(season) else 0.0,
            "prev_season_avg": prev["points"].mean() if len(prev) else 0.0,
            "top5_rate10": (g["rank"].fillna(99).to_numpy()[-10:] <= 5).mean(),
            "large_form5": large[-5:].mean() if len(large) else 0.0,
            "venue_avg": venue_all["points"].mean() if len(venue_all) else 0.0,
            "venue_starts": len(venue),
            "age": race_row["date"].year - born_map[fis],
            "last_points": pts[-1],
        })
    return pd.DataFrame(feats)


def build_training_set(races, results, athletes, hist):
    born_map = dict(zip(athletes["fiscode"], athletes["born"]))
    rows = []
    for _, race in races.iterrows():
        f = features_for(hist, race, born_map, active_only=True)
        if f.empty:
            continue
        actual = results[results["raceid"] == race["raceid"]][["fiscode", "rank", "points"]]
        f = f.merge(actual, on="fiscode", how="left")
        f["points"] = f["points"].fillna(0)
        f["raceid"] = race["raceid"]
        f["season"] = race["season"]
        f["date"] = race["date"]
        rows.append(f)
    data = pd.concat(rows, ignore_index=True)
    # Need at least one full season of history before using a race for training
    first_season = races["season"].min()
    data = data[data["season"] > first_season]
    return data.sort_values(["date", "raceid", "fiscode"]).reset_index(drop=True)


# ------------------------------------------------------------------
# 3. Model
# ------------------------------------------------------------------
def fit_model(train):
    scaler = StandardScaler().fit(train[FEATURES])
    unique_races = train["raceid"].drop_duplicates().to_numpy()
    cv_splits = []
    for tr_r, val_r in TimeSeriesSplit(n_splits=5).split(unique_races):
        tr_idx = np.flatnonzero(train["raceid"].isin(unique_races[tr_r]))
        val_idx = np.flatnonzero(train["raceid"].isin(unique_races[val_r]))
        cv_splits.append((tr_idx, val_idx))

    model = LassoCV(cv=cv_splits, random_state=RANDOM_STATE, max_iter=20000)
    model.fit(scaler.transform(train[FEATURES]), train["points"])
    return scaler, model


def top5_score(pred_order, actual_ranks):
    """Assignment scoring: 2 for exact place, 1 if in actual top 5 but wrong place."""
    actual_top5 = {fis: r for fis, r in actual_ranks.items() if r <= 5}
    score = 0
    for place, fis in enumerate(pred_order[:5], start=1):
        if fis in actual_top5:
            score += 2 if actual_top5[fis] == place else 1
    return score


def evaluate(data):
    train = data[data["season"] < TEST_FROM_SEASON].reset_index(drop=True)
    test = data[data["season"] >= TEST_FROM_SEASON].copy()
    scaler, model = fit_model(train)
    test["pred"] = model.predict(scaler.transform(test[FEATURES]))

    lasso_scores, base_scores = [], []
    for _, g in test.groupby("raceid"):
        actual = dict(zip(g["fiscode"], g["rank"].fillna(99)))
        lasso_scores.append(top5_score(g.sort_values("pred", ascending=False)["fiscode"].tolist(), actual))
        base_scores.append(top5_score(g.sort_values("form_last5", ascending=False)["fiscode"].tolist(), actual))
    mse = np.mean((test["pred"] - test["points"]) ** 2)
    base_mse = np.mean((test["form_last5"] - test["points"]) ** 2)
    print("Validation on", test["raceid"].nunique(), "competitions (seasons 2025/26 and 2026/27)")
    print(f"  LASSO     test MSE {mse:7.1f} | mean assignment score {np.mean(lasso_scores):.2f} / 10")
    print(f"  Baseline  test MSE {base_mse:7.1f} | mean assignment score {np.mean(base_scores):.2f} / 10")
    print(f"  LASSO alpha chosen by CV: {model.alpha_:.4f}")
    print("  Coefficients (standardised features):")
    for name, coef in sorted(zip(FEATURES, model.coef_), key=lambda x: -abs(x[1])):
        print(f"    {name:16s} {coef:8.3f}")
    return scaler, model


# ------------------------------------------------------------------
# 4. Forecast Engelberg
# ------------------------------------------------------------------
def forecast(data, races, athletes, hist):
    scaler, model = fit_model(data)
    born_map = dict(zip(athletes["fiscode"], athletes["born"]))
    target = pd.Series({"date": TARGET_DATE, "season": TARGET_SEASON, "venue": TARGET_VENUE, "hill": "Large"})
    f = features_for(hist, target, born_map, active_only=False)
    # Candidates: jumpers who have scored World Cup points this season
    active = hist[(hist["season"] == TARGET_SEASON) & hist["scored"]]["fiscode"].unique()
    f = f[f["fiscode"].isin(active)].copy()
    f["pred_points"] = model.predict(scaler.transform(f[FEATURES]))
    f = f.merge(athletes, on="fiscode").sort_values("pred_points", ascending=False).reset_index(drop=True)
    f.index += 1
    print("\nForecast for", TARGET_VENUE, TARGET_DATE.date(),
          "(using results up to", races["date"].max().date(), ")")
    print(f[["name", "nation", "pred_points", "form_last5", "season_avg", "venue_avg"]].head(10).round(1).to_string())
    print("\nPREDICTED TOP 5")
    for place, row in f.head(5).iterrows():
        print(f"  {place}. {row['name']} ({row['nation']})")
    return f


if __name__ == "__main__":
    races, results, athletes = load_data()
    hist = build_history(races, results, athletes)
    data = build_training_set(races, results, athletes, hist)
    print(f"Training rows: {len(data)} from {data['raceid'].nunique()} competitions\n")
    evaluate(data)
    forecast(data, races, athletes, hist)