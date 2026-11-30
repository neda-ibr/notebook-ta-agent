"""Text of the demo assignment, its model answer and the invented student submissions."""

TEMPLATE = [
    ("md", """# Bike Rental Demand

A city bike-share scheme wants to know what drives daily demand and how well it can be predicted.
`data/bike_rentals.csv` holds two years of daily records: date, season, temperature (°C),
humidity, wind speed (km/h), weather (clear / cloudy / rain), whether the day was a public holiday,
and the number of rentals.

**Submit** this notebook with every cell run and its outputs kept. Write your answers in the
markdown cells marked _Your answer here_. The report (Part 4) may be written in the notebook or
handed in as a separate `report.docx`.

Total: 10 points."""),
    ("md", "## Part 1: Data Preparation (3 points)"),
    ("md", "### 1.1 Load the data\nLoad the CSV with pandas and show its shape and first rows."),
    ("slot", "1.1"),
    ("md", """### 1.2 Clean the data
The export is not clean. Find and fix: duplicated days, values stored with the wrong type,
missing values and impossible values. Print what you found and the shape after cleaning."""),
    ("slot", "1.2"),
    ("md", """### 1.3 Feature engineering
Add at least: the month, the year and a weekend flag. Weather is categorical: add dummy columns
for it here, for the models in Part 3."""),
    ("slot", "1.3"),
    ("md", "## Part 2: Exploratory Analysis (2 points)"),
    ("md", """### 2.1 Summary statistics and plots
Show summary statistics of the numeric columns, at least two informative plots, and how
rentals relate to temperature, weather and the day of the week."""),
    ("slot", "2.1"),
    ("md", """### 2.2 Interpretation
**Q1.** Which factors are most strongly related to daily rentals, and in which direction?

**Q2.** Describe the seasonal pattern. Is there anything surprising?"""),
    ("slot", "2.2"),
    ("md", "## Part 3: Modelling (4 points)"),
    ("md", "### 3.1 Train/test split\nHold out 20% of the days as a test set (`random_state=42`)."),
    ("slot", "3.1"),
    ("md", """### 3.2 Train the models
Train a baseline that always predicts the training mean, a linear regression and a random forest."""),
    ("slot", "3.2"),
    ("md", """### 3.3 Evaluate
Report MAE, RMSE and R² **on the test set** for all three, and the random forest's feature importances."""),
    ("slot", "3.3"),
    ("md", """### 3.4 Evaluation analysis
Compare the models. Why does the better one win? Which features matter most, and does that agree
with Part 2? How large are the errors in practical terms?"""),
    ("slot", "3.4"),
    ("md", """## Part 4: Report (1 point)
Summarise your conclusions for the bike-share operator and name at least two limitations of
your analysis."""),
    ("slot", "4"),
]

# ------------------------------------------------------------------ shared code pieces

LOAD = """import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/bike_rentals.csv", parse_dates=["date"])
print(df.shape)
df.head()"""

CLEAN = """print("duplicated rows:", df.duplicated().sum())
df = df.drop_duplicates().sort_values("date").reset_index(drop=True)

# humidity is text such as "65%"
df["humidity"] = df["humidity"].str.rstrip("%").astype(float)

print("missing values:\\n", df.isna().sum()[lambda s: s > 0])
df["temperature_c"] = df["temperature_c"].interpolate()  # neighbouring days are similar

invalid = df["rentals"] < 0
print("negative rental counts:", invalid.sum())
df = df[~invalid].reset_index(drop=True)
print("shape after cleaning:", df.shape)"""

FEATURES = """df["month"] = df["date"].dt.month
df["year"] = df["date"].dt.year
df["is_weekend"] = (df["date"].dt.day_of_week >= 5).astype(int)
df = df.join(pd.get_dummies(df["weather"], prefix="weather", drop_first=True).astype(int))
df[["date", "month", "year", "is_weekend", "weather", "weather_cloudy", "weather_rain"]].head()"""

# Omar adds the date features but never encodes weather, so his Part 3 fails.
OMAR_FEATURES = """df["month"] = df["date"].dt.month
df["year"] = df["date"].dt.year
df["is_weekend"] = (df["date"].dt.day_of_week >= 5).astype(int)
df[["date", "month", "year", "is_weekend"]].head()"""

EDA = """num = ["temperature_c", "humidity", "wind_kmh", "rentals"]
print(df[num].describe().round(1))

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].scatter(df["temperature_c"], df["rentals"], s=6, alpha=0.5)
axes[0].set(xlabel="temperature (°C)", ylabel="rentals", title="Rentals vs temperature")
df.groupby("month")["rentals"].mean().plot(kind="bar", ax=axes[1], title="Mean rentals by month")
df.groupby("weather")["rentals"].mean().sort_values().plot(kind="barh", ax=axes[2], title="Mean rentals by weather")
plt.tight_layout()
plt.show()

print(df[num + ["is_weekend", "is_holiday"]].corr()["rentals"].drop("rentals").sort_values().round(2))
print(df.groupby("is_weekend")["rentals"].mean().round(0))"""

SPLIT = """from sklearn.model_selection import train_test_split

features = ["temperature_c", "humidity", "wind_kmh", "is_holiday", "is_weekend", "month", "year",
            "weather_cloudy", "weather_rain"]
X = df[features]
y = df["rentals"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(X_train.shape, X_test.shape)"""

TRAIN = """from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

baseline = np.full(len(y_test), y_train.mean())
lin = LinearRegression().fit(X_train, y_train)
rf = RandomForestRegressor(n_estimators=300, random_state=42).fit(X_train, y_train)"""

EVALUATE = """from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def scores(pred):
    return {"MAE": mean_absolute_error(y_test, pred),
            "RMSE": mean_squared_error(y_test, pred) ** 0.5,
            "R2": r2_score(y_test, pred)}

results = pd.DataFrame({"baseline": scores(baseline),
                        "linear regression": scores(lin.predict(X_test)),
                        "random forest": scores(rf.predict(X_test))}).T
print(results.round(2))
print(pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).round(3))"""

ANSWER_22 = """**Q1.** Temperature is by far the strongest factor (correlation 0.84): warmer days have many more
rentals, roughly linearly up to the mid-20s °C. Humidity is negatively related (-0.56), partly because
humid days are more often rainy and cold. Weather matters a lot: rainy days average about 1,300 rentals
against about 3,200 on clear days. Weekends are busier than weekdays (about 2,840 against 2,430).
Wind and holidays are only weakly related.

**Q2.** Rentals follow the temperature: lowest in January (about 780 a day), rising to a peak in July
(about 4,300), then falling again. Two surprises: 31 days have zero rentals, almost all cold, rainy winter
days; and 2025 is about 600 rentals a day busier than 2024, which suggests the scheme is growing."""

ANSWER_34 = """Both models beat the baseline by a wide margin (baseline RMSE 1,451). **Linear regression is the best
model** (RMSE 388, R² 0.93) and beats the random forest (RMSE 469, R² 0.89). The effect of temperature is
close to linear and the other effects (rain, weekend, year) add on top of it, which is exactly what a linear
model captures. The random forest has to approximate the smooth temperature trend with steps, is noisier
with only 580 training days, and cannot extrapolate beyond the values it saw.

The importances agree with Part 2: temperature dominates (0.75), then rain (0.14); year, wind, humidity and
the weekend flag add little once temperature and rain are known. Humidity looked important in Part 2 only
because it goes with rain and cold.

In practical terms the linear model is off by about 300 bikes a day on average (MAE 304), about 12% of an
average day: good enough to plan staff and bike redistribution, not to predict exact daily stock."""

ANSWER_4 = """**Conclusions.** Daily demand is driven mainly by temperature and rain: a clear 25 °C summer day sees
about four times the rentals of a cold, rainy winter day. Weekends add about 400 rentals, and demand grew by
about 600 a day from 2024 to 2025. A simple linear model predicts daily rentals to within about 300 bikes on
average (R² 0.93), so a weather forecast is enough to plan staffing and redistribution a few days ahead.

**Limitations.**
- Only two years of data: the growth cannot be told apart from a one-off good year.
- The random split puts days from the same weeks in both sets, so the test error is probably optimistic; a
  split by time (train on the past, test on later months) would be more honest.
- Missing temperatures were interpolated, and zero-rental days may be closures rather than low demand.
- Events, station capacity and prices also affect demand and are not in the data."""

ANSWER = {"slots": {
    "1.1": [("code", LOAD)],
    "1.2": [("code", CLEAN)],
    "1.3": [("code", FEATURES)],
    "2.1": [("code", EDA)],
    "2.2": [("md", ANSWER_22)],
    "3.1": [("code", SPLIT)],
    "3.2": [("code", TRAIN)],
    "3.3": [("code", EVALUATE)],
    "3.4": [("md", ANSWER_34)],
    "4": [("md", ANSWER_4)],
}}

# ------------------------------------------------------------------ invented students

MAYA_CLEAN = """dups = df.duplicated()
print("duplicates:", dups.sum())
df = df[~dups].copy()

df["humidity"] = pd.to_numeric(df["humidity"].str.replace("%", ""))
print("missing per column:")
print(df.isna().sum())

# fill a missing temperature with the median of the same month
month_median = df.groupby(df["date"].dt.month)["temperature_c"].transform("median")
df["temperature_c"] = df["temperature_c"].fillna(month_median)

bad = df["rentals"] < 0  # a counter cannot go below zero
print("rows with negative rentals:", bad.sum())
df = df[~bad].reset_index(drop=True)
print("clean shape:", df.shape)"""

MAYA_EDA = """cols = ["temperature_c", "humidity", "wind_kmh", "rentals"]
display(df[cols].describe().round(1))

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
df.plot.scatter(x="temperature_c", y="rentals", s=5, ax=ax[0], title="Rentals vs temperature")
df.boxplot(column="rentals", by="weather", ax=ax[1])
ax[1].set_title("Rentals by weather")
df.groupby("month")["rentals"].mean().plot(ax=ax[2], marker="o", title="Mean rentals per month")
plt.suptitle("")
plt.tight_layout()
plt.show()

print(df[cols].corr()["rentals"].round(2))
print("weekday / weekend mean:", df.groupby("is_weekend")["rentals"].mean().round().to_dict())"""

MAYA_22 = """**Q1.** Temperature is the main driver: the correlation with rentals is 0.84 and the scatter plot is
almost a straight line up to about 25 °C. Rain is the second factor: rainy days have far fewer rentals
than a clear one (about 1,300 against 3,200 on average). Humidity has a negative correlation (-0.56), but I think
that is mostly because humid days are colder and rainier. Weekends are busier (about 2,840 against 2,430 on
weekdays). Wind barely matters.

**Q2.** There is a strong yearly cycle that follows the temperature, from under 800 rentals a day in January to
about 4,300 in July. What surprised me: some winter days have zero rentals, and the second year is clearly
busier than the first at the same time of year, so usage is growing."""

MAYA_34 = """The baseline is useless (R² about 0), so both models learn something real. The linear regression wins
(MAE 296, RMSE 375, R² 0.93) over the random forest (MAE 347, RMSE 447, R² 0.90). I expected the forest to
win, but the data explain why it does not: rentals rise almost linearly with temperature and rain lowers them by
a roughly constant amount, so a linear model is the right shape. The forest approximates that line with steps,
and 580 training days is not much for it.

The forest's importances match Part 2: temperature (0.75) and rain (0.14) carry almost everything; humidity
drops to 0.02 once temperature and rain are in the model, which confirms it was a proxy.

An average error of about 300 bikes is roughly 12% of a typical day, fine for planning but not exact."""

MAYA_4 = """**Conclusions.** Warm, dry days bring the riders: temperature and rain explain most of the variation,
weekends add a few hundred rentals and demand grew between the two years. A linear model with weather
features predicts a day's rentals to within about 300 bikes, so the operator can plan staffing and bike
redistribution from the weather forecast.

**Limitations.**
1. With two years I cannot tell whether the growth will continue.
2. I filled missing temperatures with monthly medians, which hides some day-to-day variation.
3. The test set is a random sample of days, so it is not a true forecast of future days."""

LEO_22 = """**Q1.** Temperature and weather affect rentals.

**Q2.** There is seasonality, more rentals in summer."""

LEO_34 = "The linear regression is the best model because it has the lowest RMSE and the highest R². Temperature is the most important feature."

LEO_4 = "People rent more bikes when it is warm and dry. Limitation: the dataset is small."

SOFIA_CLEAN = """df["humidity"] = df["humidity"].str.rstrip("%").astype(float)
df["temperature_c"] = df["temperature_c"].fillna(df["temperature_c"].mean())
print(df.isna().sum().sum(), "missing values left")
print(df.shape)"""

SOFIA_EVALUATE = """from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def scores(y_true, pred):
    return {"MAE": mean_absolute_error(y_true, pred),
            "RMSE": mean_squared_error(y_true, pred) ** 0.5,
            "R2": r2_score(y_true, pred)}

results = pd.DataFrame({
    "baseline": scores(y_train, np.full(len(y_train), y_train.mean())),
    "linear regression": scores(y_train, lin.predict(X_train)),
    "random forest": scores(y_train, rf.predict(X_train)),
}).T
print(results.round(2))
print(pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).round(3))"""

SOFIA_22 = """**Q1.** Temperature has the strongest relationship with rentals (correlation 0.84, positive). Humidity is
negative (-0.56). Rain clearly lowers rentals, and weekends have more rentals than weekdays.

**Q2.** Rentals are lowest in winter (January) and highest in summer (July), following the temperature.
Surprisingly, some days have zero rentals, all in winter."""

SOFIA_34 = """The random forest is clearly the best model, with an R² of 0.98 and an RMSE of only 220, much
better than the linear regression (R² 0.88). Random forests can capture non-linear patterns and interactions
between features, which a linear model cannot. Temperature is the most important feature, which agrees with the
scatter plot in Part 2. The errors are very small, so the model can predict the exact demand for each day."""

SOFIA_4 = """**Conclusions.** Temperature and rain drive demand, and a random forest predicts it very accurately.
The operator could use it with the weather forecast to plan the number of bikes.

**Limitations.** The data only cover one city and two years, and events such as concerts or strikes are not
included, so unusual days will be predicted badly."""

OMAR_EDA = """print(df.describe())
df["rentals"].hist(bins=30)
plt.title("Distribution of daily rentals")
plt.show()
plt.scatter(df["temperature_c"], df["rentals"], s=5)
plt.xlabel("temperature")
plt.ylabel("rentals")
plt.show()
print(df[["temperature_c", "humidity", "wind_kmh", "rentals"]].corr()["rentals"])
print(df.groupby("weather")["rentals"].mean())"""

OMAR_22 = """**Q1.** Temperature has the strongest positive relationship (0.84). Humidity is negative. Rain lowers rentals a lot.

**Q2.** Rentals peak in summer and are lowest in winter."""

OMAR_SPLIT = """from sklearn.model_selection import train_test_split

features = ["temperature_c", "humidity", "wind_kmh", "is_holiday", "is_weekend", "month", "year",
            "weather_rain", "weather_cloudy"]
X = df[features]
y = df["rentals"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)"""

INES_TRAIN = """from sklearn.linear_model import LinearRegression

baseline = np.full(len(y_test), y_train.mean())
lin = LinearRegression().fit(X_train, y_train)"""

INES_EVALUATE = """from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def scores(pred):
    return {"MAE": mean_absolute_error(y_test, pred),
            "RMSE": mean_squared_error(y_test, pred) ** 0.5,
            "R2": r2_score(y_test, pred)}

print(pd.DataFrame({"baseline": scores(baseline), "linear regression": scores(lin.predict(X_test))}).T.round(2))
print(pd.Series(lin.coef_, index=X.columns).round(1).sort_values())"""

INES_REPORT = [
    ("h", "1. What drives demand (Part 2.2)"),
    ("p", "Q1. Temperature is the strongest factor: its correlation with rentals is 0.84, and the scatter plot "
          "shows rentals rising steadily with temperature up to the mid-20s. Rain is next: rainy days average about "
          "1,300 rentals against about 3,200 on clear days. Humidity is negatively correlated (-0.56), but humid days "
          "are also the rainy and cold ones, so it is not clear it has an effect of its own. Weekends are busier by "
          "about 400 rentals. Wind and holidays matter little."),
    ("p", "Q2. Demand follows the seasons, from about 780 rentals a day in January to about 4,300 in July. "
          "Surprising: a few winter days have no rentals at all, and 2025 is busier than 2024 throughout the year."),
    ("h", "2. Evaluation analysis (Part 3.4)"),
    ("p", "The linear regression is far better than the baseline: MAE 304 against 1,231, RMSE 388 against 1,451, and "
          "R² 0.93 against about 0. It works well because rentals rise almost linearly with temperature and the other "
          "factors shift the level up or down. The coefficients agree with Part 2: rain lowers rentals by about 1,400 a "
          "day, each degree adds about 140, a weekend adds about 400 and 2025 adds about 550 against 2024; humidity "
          "and wind have small negative coefficients."),
    ("p", "An average error of about 300 bikes is about 12% of an average day: useful for planning, not exact."),
    ("h", "3. Conclusions and limitations (Part 4)"),
    ("p", "Temperature and rain explain most of the daily demand, and a linear model predicts it to within about 300 "
          "bikes, so the operator can plan staffing and redistribution from the weather forecast."),
    ("p", "Limitations: only two years of data, so the growth trend is uncertain; the random train/test split is not "
          "a real forecast of future days; and events, prices and station capacity are not in the data."),
]

SEE_REPORT = lambda section: [("md", f"_See report.docx, section {section}._")]

STUDENTS = {
    "maya.chen": {"slots": {
        "1.1": [("code", LOAD)], "1.2": [("code", MAYA_CLEAN)], "1.3": [("code", FEATURES)],
        "2.1": [("code", MAYA_EDA)], "2.2": [("md", MAYA_22)],
        "3.1": [("code", SPLIT)], "3.2": [("code", TRAIN)], "3.3": [("code", EVALUATE)],
        "3.4": [("md", MAYA_34)], "4": [("md", MAYA_4)]}},
    "leo.martins": {"slots": {
        "1.1": [("code", LOAD)], "1.2": [("code", CLEAN)], "1.3": [("code", FEATURES)],
        "2.1": [("code", EDA)], "2.2": [("md", LEO_22)],
        "3.1": [("code", SPLIT)], "3.2": [("code", TRAIN)], "3.3": [("code", EVALUATE)],
        "3.4": [("md", LEO_34)], "4": [("md", LEO_4)]}},
    "sofia.novak": {"slots": {
        "1.1": [("code", LOAD)], "1.2": [("code", SOFIA_CLEAN)], "1.3": [("code", FEATURES)],
        "2.1": [("code", EDA)], "2.2": [("md", SOFIA_22)],
        "3.1": [("code", SPLIT)], "3.2": [("code", TRAIN)], "3.3": [("code", SOFIA_EVALUATE)],
        "3.4": [("md", SOFIA_34)], "4": [("md", SOFIA_4)]}},
    "omar.haddad": {"slots": {
        "1.1": [("code", LOAD)], "1.2": [("code", CLEAN)], "1.3": [("code", OMAR_FEATURES)],
        "2.1": [("code", OMAR_EDA)], "2.2": [("md", OMAR_22)],
        "3.1": [("code", OMAR_SPLIT)], "3.2": [("code", TRAIN)], "3.3": [("code", EVALUATE)]}},
    "ines.duarte": {"slots": {
        "1.1": [("code", LOAD)], "1.2": [("code", CLEAN)], "1.3": [("code", FEATURES)],
        "2.1": [("code", EDA)], "2.2": SEE_REPORT(1),
        "3.1": [("code", SPLIT)], "3.2": [("code", INES_TRAIN)], "3.3": [("code", INES_EVALUATE)],
        "3.4": SEE_REPORT(2), "4": SEE_REPORT(3)},
        "report": INES_REPORT},
    "tom.becker": {"slots": {
        "1.1": [("code", LOAD)], "1.2": [("code", "df.info()")],
        "2.1": [("code", 'print(df.describe())\ndf["rentals"].hist()\nplt.show()')],
        "2.2": [("md", "Rentals are higher in summer.")]}},
}

# The grades each submission was written to earn (columns F..M) and a one-line reason.
REFERENCE = {
    "maya.chen": ([2, 1, 1, 1, 2, 0.5, 1.5, 1], "Complete and correct throughout; clear, well-argued analysis."),
    "leo.martins": ([2, 1, 1, 0.5, 2, 0.5, 0.75, 0.5],
                    "Code correct. -0.5 Part 2.2: no directions or numbers. -0.75 Part 3.4: no explanation of why the "
                    "linear model wins, no link to Part 2, no practical size of errors. -0.5 report: one limitation."),
    "sofia.novak": ([1.25, 1, 1, 1, 1.5, 0.5, 0.75, 1],
                    "-0.75 cleaning: duplicated days and negative rental counts not handled. -0.5 metrics computed on the "
                    "training set. -0.75 analysis: overfitting not recognised; claims exact predictions."),
    "omar.haddad": ([1.75, 1, 1, 0.75, 0.5, 0, 0, 0],
                    "-0.25 weather never encoded. -0.25 Part 2.2: no surprise discussed. Part 3 fails with a KeyError, "
                    "so no model is trained or evaluated (-1.5, -0.5). No evaluation analysis or report."),
    "ines.duarte": ([2, 1, 1, 1, 1.5, 0.5, 1.25, 1],
                    "-0.5 no random forest trained. -0.25 analysis compares only one model with the baseline. "
                    "Interpretation and conclusions in report.docx are good."),
    "tom.becker": ([0.25, 0.5, 0.5, 0.25, 0, 0, 0, 0],
                   "Data loaded but not cleaned and no features added; one plot; one-line interpretation; Parts 3 and 4 "
                   "not done."),
}
