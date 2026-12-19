#!/usr/bin/env python
# coding: utf-8

# # Bike-Sharing Rental — Exploratory Data Analysis (EDA)
# 
# **Project objective:** Understand hourly bike rental demand and its relationship with time, weather, season, and calendar conditions to support demand forecasting.

# ## 1. Import libraries and load the data

# In[7]:


import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.figsize"] = (10, 5)

raw_df = pd.read_csv('/content/Dataset (2) (1) (1) (1).csv')

print(f"Rows: {raw_df.shape[0]:,} | Columns: {raw_df.shape[1]}")
display(raw_df.head())


# ## 2. Dataset structure and dictionary

# In[8]:


print("Column names:")
print(raw_df.columns.tolist())

print("\\nData types and non-null counts:")
raw_df.info()

display(raw_df.describe(include="all").T)


# ### Column groups
# 
# - **Record/date:** `instant`, `dteday`
# - **Calendar:** `season`, `yr`, `mnth`, `hr`, `holiday`, `weekday`, `workingday`
# - **Weather:** `weathersit`, `temp`, `atemp`, `hum`, `windspeed`
# - **Users and target:** `casual`, `registered`, `cnt`
# 
# The project dictionary describes `cnt` as total rentals, with `casual` and `registered` representing user groups. It describes temperature, feeling temperature, humidity, and windspeed as normalized measurements.

# ## 3. Initial data-quality checks

# In[9]:


# The source file uses '?' as a missing-value placeholder in some fields.
df = raw_df.replace(r"^\s*\?\s*$", np.nan, regex=True).copy()

print("Missing values by column (after interpreting '?' as missing):")
display(df.isna().sum().sort_values(ascending=False).to_frame("missing_count"))

print("Total missing cells:", int(df.isna().sum().sum()))
print("Fully duplicated rows:", int(df.duplicated().sum()))
print("Unique instant values:", df["instant"].nunique())
print("Rows with missing target cnt:", int(df["cnt"].isna().sum()))


# ## 4. Clean and standardize data types

# In[10]:


# Parse dates using the format observed in the supplied CSV: DD-MM-YYYY
df["dteday"] = pd.to_datetime(df["dteday"], format="%d-%m-%Y", errors="coerce")

numeric_cols = [
    "instant", "yr", "mnth", "hr", "weekday",
    "temp", "atemp", "hum", "windspeed",
    "casual", "registered", "cnt"
]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Trim text fields
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

# Show categories, including any unexpected/missing values
for col in ["season", "holiday", "workingday", "weathersit"]:
    print(f"\n{col}:")
    display(df[col].value_counts(dropna=False).to_frame("count"))

print("\nData types after conversion:")
display(df.dtypes.to_frame("dtype"))


# ### Cleaning notes
# 
# - `?` values are treated as missing values, not as valid categories.
# - The CSV contains the label `springer` in `season`. It is retained as-is in the working data until the project owner confirms that it is intended to mean `spring`; do not silently change source labels.
# - `dteday` is parsed using the date format observed in the file (`DD-MM-YYYY`).
# - The target `cnt` is not imputed. Rows with missing target values should be excluded from model training; in this dataset, `cnt` has no missing values.

# ## 5. Missing values and duplicates

# In[11]:


missing_summary = pd.DataFrame({
    "missing_count": df.isna().sum(),
    "missing_percent": (df.isna().mean() * 100).round(3)
}).sort_values("missing_count", ascending=False)
display(missing_summary)

print("Duplicate rows:", int(df.duplicated().sum()))

# Inspect rows containing any missing value
rows_with_missing = df[df.isna().any(axis=1)]
print("Rows containing at least one missing value:", len(rows_with_missing))
display(rows_with_missing.head(10))


# ## 6. Prepare an EDA analysis copy

# In[12]:


eda_df = df.copy()

# Impute feature columns for plotting only:
# numeric features -> median; categorical features -> mode.
# Do not impute target cnt; retain only rows with a known target for target analyses.
target = "cnt"
feature_cols = [c for c in eda_df.columns if c != target]

num_features = eda_df[feature_cols].select_dtypes(include="number").columns
cat_features = eda_df[feature_cols].select_dtypes(exclude="number").columns

for col in num_features:
    if eda_df[col].isna().any():
        eda_df[col] = eda_df[col].fillna(eda_df[col].median())

for col in cat_features:
    if eda_df[col].isna().any() and eda_df[col].notna().any():
        eda_df[col] = eda_df[col].fillna(eda_df[col].mode().iloc[0])

eda_df = eda_df.dropna(subset=["cnt"])

print("Missing values remaining in EDA copy:", int(eda_df.isna().sum().sum()))
print("EDA rows:", len(eda_df))


# ## 7. Univariate analysis

# In[13]:


fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(data=eda_df, x="cnt", bins=40, kde=True, ax=axes[0])
axes[0].set_title("Distribution of Hourly Bike Rentals")
axes[0].set_xlabel("Total rentals (cnt)")

sns.boxplot(data=eda_df, x="cnt", ax=axes[1])
axes[1].set_title("Boxplot of Hourly Bike Rentals")
axes[1].set_xlabel("Total rentals (cnt)")
plt.tight_layout()
plt.show()

display(eda_df[["cnt", "casual", "registered", "temp", "atemp", "hum", "windspeed"]].describe().T)


# ## 8. Demand by hour of day

# In[14]:


hourly = eda_df.groupby("hr", as_index=False)["cnt"].mean()

plt.figure(figsize=(12, 5))
sns.lineplot(data=hourly, x="hr", y="cnt", marker="o")
plt.xticks(range(24))
plt.title("Average Hourly Bike Rentals by Hour of Day")
plt.xlabel("Hour (0–23)")
plt.ylabel("Mean rentals per hour")
plt.show()

display(hourly.sort_values("cnt", ascending=False).head(5))


# ## 9. Hourly Demand on Working Days vs Non-Working Days

# In[15]:


# Calculate average hourly demand for working and non-working days
hourly_demand = (
    eda_df.groupby(["hr", "workingday"])["cnt"]
    .mean()
    .reset_index()
)

# Rename the categories for a clearer legend
hourly_demand["day_type"] = hourly_demand["workingday"].replace({
    "No work": "Non-Working Day",
    "Working Day": "Working Day"
})

plt.figure(figsize=(12, 5))

sns.lineplot(
    data=hourly_demand,
    x="hr",
    y="cnt",
    hue="day_type",
    hue_order=["Non-Working Day", "Working Day"],
    marker="o"
)

plt.title("Hourly Bike Rental Demand: Working Days vs Non-Working Days")
plt.xlabel("Hour of the Day")
plt.ylabel("Average Number of Rentals")
plt.xticks(range(24))
plt.legend(title="Day Type")

plt.tight_layout()
plt.show()


# ## 10. Demand by season, weekday, and working-day status

# In[16]:


fig, axes = plt.subplots(1, 3, figsize=(18, 5))

sns.barplot(data=eda_df, x="season", y="cnt", estimator="mean", errorbar=None, ax=axes[0])
axes[0].set_title("Average Rentals by Season")
axes[0].tick_params(axis="x", rotation=20)

sns.barplot(data=eda_df, x="weekday", y="cnt", estimator="mean", errorbar=None, ax=axes[1])
axes[1].set_title("Average Rentals by Weekday")
axes[1].set_xlabel("Weekday code")

sns.barplot(data=eda_df, x="workingday", y="cnt", estimator="mean", errorbar=None, ax=axes[2])
axes[2].set_title("Average Rentals by Working-Day Status")
axes[2].tick_params(axis="x", rotation=20)

plt.tight_layout()
plt.show()


# ## 11. Demand by weather and temperature

# In[17]:


fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.barplot(data=eda_df, x="weathersit", y="cnt", estimator="mean", errorbar=None, ax=axes[0])
axes[0].set_title("Average Rentals by Weather Situation")
axes[0].tick_params(axis="x", rotation=20)

sns.scatterplot(data=eda_df, x="temp", y="cnt", alpha=0.25, s=18, ax=axes[1])
axes[1].set_title("Temperature vs. Hourly Rentals")
axes[1].set_xlabel("Normalized temperature")
axes[1].set_ylabel("Total rentals (cnt)")

plt.tight_layout()
plt.show()


# ## 12. Time-series trend

# In[18]:


daily = (eda_df.groupby("dteday", as_index=False)["cnt"]
         .sum()
         .sort_values("dteday"))

plt.figure(figsize=(15, 5))
sns.lineplot(data=daily, x="dteday", y="cnt", linewidth=1)
plt.title("Total Bike Rentals per Day")
plt.xlabel("Date")
plt.ylabel("Daily rentals")
plt.tight_layout()
plt.show()

# Annual comparison, using the year field from the source
yearly = eda_df.groupby("yr", as_index=False)["cnt"].mean()
display(yearly)


# ## 13. Correlation analysis

# In[19]:


corr_cols = ["hr", "weekday", "temp", "atemp", "hum", "windspeed",
             "casual", "registered", "cnt"]
corr = eda_df[corr_cols].corr(numeric_only=True)

plt.figure(figsize=(11, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True)
plt.title("Correlation Matrix")
plt.tight_layout()
plt.show()


# ## 14. Outlier review using the IQR method

# In[20]:


q1 = eda_df["cnt"].quantile(0.25)
q3 = eda_df["cnt"].quantile(0.75)
iqr = q3 - q1
lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr

outlier_mask = (eda_df["cnt"] < lower) | (eda_df["cnt"] > upper)
outlier_rows = eda_df.loc[outlier_mask]

print(f"Q1={q1:.2f}, Q3={q3:.2f}, IQR={iqr:.2f}")
print(f"IQR bounds: [{lower:.2f}, {upper:.2f}]")
print(f"Potential cnt outliers: {len(outlier_rows):,} ({outlier_mask.mean()*100:.2f}%)")

display(outlier_rows[["dteday", "hr", "season", "weathersit", "cnt"]].head(10))


# **Interpretation:** IQR flags unusual values statistically; it does not prove they are data errors. High demand may be genuine peak-hour or seasonal behavior. Inspect flagged records and retain valid observations unless a data-quality reason supports removal or transformation.

# ## 15. Target consistency check

# In[21]:


# The total should equal casual + registered when both components are available.
components = eda_df[["casual", "registered", "cnt"]].dropna()
mismatch = components[components["casual"] + components["registered"] != components["cnt"]]

print("Rows checked:", len(components))
print("Rows where casual + registered != cnt:", len(mismatch))
display(mismatch.head())


# ## 16. EDA summary and modeling considerations

# In[22]:


summary = {
    "Rows in source": len(raw_df),
    "Columns in source": raw_df.shape[1],
    "Missing cells after interpreting '?'": int(df.isna().sum().sum()),
    "Duplicate rows": int(df.duplicated().sum()),
    "Missing target values (cnt)": int(df["cnt"].isna().sum()),
    "Minimum cnt": float(df["cnt"].min()),
    "Median cnt": float(df["cnt"].median()),
    "Mean cnt": float(df["cnt"].mean()),
    "Maximum cnt": float(df["cnt"].max()),
    "Date start": str(df["dteday"].min().date()),
    "Date end": str(df["dteday"].max().date())
}
display(pd.Series(summary, name="EDA summary").to_frame())


# ## 17. Feature Engineering
# 
# In this section, we will prepare the dataset for machine learning by creating useful features and removing unnecessary columns. We will also separate the input features and target variable for model building.

# In[23]:


#Creating cyclical hour features
import numpy as np
df["hour_sin"] = np.sin(2 * np.pi * df["hr"]/24)
df["hour_cos"] = np.cos(2 * np.pi * df["hr"]/24)


# In[24]:


#Removing columns that are not suitable as model inputs
model_df = df.drop(
    columns=["instant", "casual", "registered"]
).copy()


# In[25]:


#Separating features and target variable
X=model_df.drop(columns=["cnt", "dteday"])
y=model_df["cnt"]

print("Features shape:", X.shape)
print("Target shape:",y.shape)


# # Bike-Sharing Rental Demand Prediction
# ## Part 2: Model Building, Hyperparameter Tuning and Model Evaluation
# 
# **Project objective:** Predict hourly bike rental demand (`cnt`) using calendar, weather and time-related features.
# 
# This notebook continues the completed EDA and feature-engineering notebook. It does not repeat EDA. The five models required for this project are Decision Tree, Random Forest, Gradient Boosting, XGBoost and LightGBM.

# ## 18. Import additional libraries
# 
# We import the scikit-learn tools for preprocessing, pipelines, chronological validation, hyperparameter tuning and evaluation. XGBoost and LightGBM are separate libraries and must be installed if they are not available.

# In[26]:


# Install these packages in a separate notebook cell only if needed:
# %pip install -U scikit-learn xgboost lightgbm joblib

import json
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.inspection import permutation_importance

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

sns.set_theme(style="whitegrid", context="notebook")
RANDOM_STATE = 42

print("All required libraries imported successfully.")


# ## 19. Data preparation for modelling
# 
# We verify the target, dimensions, data types and missing values. The target `cnt` must never be included in the predictors. The columns `instant`, `casual`, `registered` and `dteday` are not model predictors.
# 
# We preserve `hour_sin` and `hour_cos`. We also retain the original `season` labels, including `springer`, because the supplied notebook has not confirmed that this label should be changed.
# 

# In[27]:


# Confirm that the expected variables were created in the EDA notebook.
required_variables = ["df", "model_df", "X", "y"]
missing_variables = [name for name in required_variables if name not in globals()]
if missing_variables:
    raise NameError(
        f"Run the original EDA notebook through Feature Engineering first. "
        f"Missing variables: {missing_variables}"
    )

# Remove rows only if the target itself is missing.
valid_target = y.notna()
X = X.loc[valid_target].copy()
y = y.loc[valid_target].copy()

# Explicitly verify forbidden columns are not predictors.
for forbidden in ["cnt", "instant", "casual", "registered", "dteday"]:
    if forbidden in X.columns:
        raise ValueError(f"Forbidden predictor found in X: {forbidden}")

assert "hour_sin" in X.columns and "hour_cos" in X.columns
assert y.name == "cnt"

print("X shape:", X.shape)
print("y shape:", y.shape)
print("\nTarget variable:", y.name)
print("\nFeature data types:")
display(X.dtypes.to_frame("data_type"))

print("\nMissing values in predictors:")
display(X.isna().sum().sort_values(ascending=False).to_frame("missing_count"))

print("\nTarget summary:")
display(y.describe().to_frame("cnt"))


# ## 20. Chronological train-test split (80:20)
# 
# This is a time-dependent hourly demand problem. A random split could place later observations in training and earlier observations in testing, allowing the model to learn from the future. Instead, we sort by date and hour and reserve the most recent 20% of rows for testing.
# 
# The test set remains untouched during hyperparameter selection.

# In[31]:


# Build a date-and-hour sorting key using the existing cleaned dataframe.
time_key = df.loc[X.index, ["dteday", "hr"]].copy()
time_key["dteday"] = pd.to_datetime(time_key["dteday"], errors="coerce")

if time_key["dteday"].isna().any():
    raise ValueError("Some modelling rows have invalid dates; inspect df['dteday'].")

# Stable sorting preserves deterministic ordering where keys are equal.
ordered_index = (
    time_key.sort_values(["dteday", "hr"], kind="mergesort")
    .index
)

X = X.loc[ordered_index].copy()
y = y.loc[ordered_index].copy()
time_key = time_key.loc[ordered_index].copy()

split_point = int(len(X) * 0.80)

X_train = X.iloc[:split_point].copy()
X_test = X.iloc[split_point:].copy()
y_train = y.iloc[:split_point].copy()
y_test = y.iloc[split_point:].copy()

train_dates = time_key.iloc[:split_point]["dteday"]
test_dates = time_key.iloc[split_point:]["dteday"]

print("Training feature shape:", X_train.shape)
print("Testing feature shape:", X_test.shape)
print("Training target shape:", y_train.shape)
print("Testing target shape:", y_test.shape)
print("\nTraining date range:", train_dates.min(), "to", train_dates.max())
print("Testing date range:", test_dates.min(), "to", test_dates.max())


# In[29]:


#Plotting the chronological data of Train-Test Split
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(train_dates.to_numpy(), y_train.to_numpy(), label="Training target", linewidth=0.7)
ax.plot(test_dates.to_numpy(), y_test.to_numpy(), label="Testing target", linewidth=0.7)
ax.set_title("Chronological Train-Test Split")
ax.set_xlabel("Date")
ax.set_ylabel("Hourly bike rentals (cnt)")
ax.legend()
plt.tight_layout()
plt.show()


# In[30]:


print("\nTraining target distribution:")
display(y_train.describe().to_frame("Training cnt"))
print("\nTesting target distribution:")
display(y_test.describe().to_frame("Testing cnt"))


# ## 21. Preprocessing pipeline
# 
# The dataset contains numerical and categorical predictors. Numerical missing values are imputed with the median. Categorical missing values are imputed with the most frequent category and then one-hot encoded.
# 
# The preprocessing is placed inside a scikit-learn `Pipeline`. During cross-validation, each fold learns its imputation values and category vocabulary only from that fold's training portion. This prevents preprocessing leakage.

# In[32]:


numeric_features = X_train.select_dtypes(include=["number"]).columns.tolist()
categorical_features = X_train.select_dtypes(
    include=["object", "category", "string", "bool"]
).columns.tolist()

# Compatibility with both newer and older scikit-learn versions.
try:
    one_hot = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
except TypeError:
    one_hot = OneHotEncoder(handle_unknown="ignore", sparse=True)

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", one_hot)
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ],
    remainder="drop"
)

print("Numerical features:", numeric_features)
print("Categorical features:", categorical_features)
print("Total input columns:", len(numeric_features) + len(categorical_features))


# ## 22. Baseline model building
# 
# We train exactly five regression models with sensible starting configurations. All five use the same chronological training and test sets and the same preprocessing pipeline.
# 
# We store the fitted pipelines and their training/test predictions so that all models can be evaluated consistently.

# In[33]:


baseline_models = {}
baseline_pipelines = {}
baseline_predictions = {}
baseline_fit_times = {}


# The Five models used in this model building part are:
# 1. Decision Tree
# 2. Random Forest
# 3. Gradient Boosting
# 4. XgBoost
# 5. LightGBM

# In[34]:


# Train the Decision Tree baseline model.
model_name = 'Decision Tree'
estimator = DecisionTreeRegressor(random_state=RANDOM_STATE)
baseline_models[model_name] = estimator

pipe = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", estimator)
])

print(f"Training {model_name}...")
start = time.time()
pipe.fit(X_train, y_train)
baseline_fit_times[model_name] = time.time() - start

baseline_pipelines[model_name] = pipe
baseline_predictions[model_name] = {
    "train": pipe.predict(X_train),
    "test": pipe.predict(X_test)
}
print(f"{model_name} baseline model trained.")


# In[35]:


# Train the Random Forest baseline model.
model_name = 'Random Forest'
estimator = RandomForestRegressor(
    n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1
)
baseline_models[model_name] = estimator

pipe = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", estimator)
])

print(f"Training {model_name}...")
start = time.time()
pipe.fit(X_train, y_train)
baseline_fit_times[model_name] = time.time() - start

baseline_pipelines[model_name] = pipe
baseline_predictions[model_name] = {
    "train": pipe.predict(X_train),
    "test": pipe.predict(X_test)
}
print(f"{model_name} baseline model trained.")


# In[36]:


# Train the Gradient Boosting baseline model.
model_name = 'Gradient Boosting'
estimator = GradientBoostingRegressor(random_state=RANDOM_STATE)
baseline_models[model_name] = estimator

pipe = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", estimator)
])

print(f"Training {model_name}...")
start = time.time()
pipe.fit(X_train, y_train)
baseline_fit_times[model_name] = time.time() - start

baseline_pipelines[model_name] = pipe
baseline_predictions[model_name] = {
    "train": pipe.predict(X_train),
    "test": pipe.predict(X_test)
}
print(f"{model_name} baseline model trained.")


# In[37]:


# Train the XGBoost baseline model.
model_name = 'XGBoost'
estimator = XGBRegressor(
    objective="reg:squarederror",
    n_estimators=150,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbosity=0
)
baseline_models[model_name] = estimator

pipe = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", estimator)
])

print(f"Training {model_name}...")
start = time.time()
pipe.fit(X_train, y_train)
baseline_fit_times[model_name] = time.time() - start

baseline_pipelines[model_name] = pipe
baseline_predictions[model_name] = {
    "train": pipe.predict(X_train),
    "test": pipe.predict(X_test)
}
print(f"{model_name} baseline model trained.")


# In[38]:


# Train the LightGBM baseline model.
model_name = 'LightGBM'
estimator = LGBMRegressor(
    objective="regression",
    n_estimators=150,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbosity=-1
)
baseline_models[model_name] = estimator

pipe = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", estimator)
])

print(f"Training {model_name}...")
start = time.time()
pipe.fit(X_train, y_train)
baseline_fit_times[model_name] = time.time() - start

baseline_pipelines[model_name] = pipe
baseline_predictions[model_name] = {
    "train": pipe.predict(X_train),
    "test": pipe.predict(X_test)
}
print(f"{model_name} baseline model trained.")


# ## 23. Baseline model evaluation
# 
# We calculate MAE, RMSE and R-squared for each model. Training metrics show how well the model fits the data it learned from; test metrics estimate performance on the later, unseen observations.
# 
# A large gap between training and testing error can indicate overfitting.

# In[39]:


def regression_metrics(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2_score(actual, predicted)
    }

baseline_rows = []
for name, pred in baseline_predictions.items():
    train_metrics = regression_metrics(y_train, pred["train"])
    test_metrics = regression_metrics(y_test, pred["test"])

    baseline_rows.append({
        "Model": name,
        "Training MAE": train_metrics["MAE"],
        "Testing MAE": test_metrics["MAE"],
        "Training RMSE": train_metrics["RMSE"],
        "Testing RMSE": test_metrics["RMSE"],
        "Testing R2": test_metrics["R2"]
    })

baseline_results = pd.DataFrame(baseline_rows).sort_values("Testing RMSE")
display(baseline_results.round(4))


# ## 24. Hyperparameter tuning using GridSearchCV
# 
# We tune each of the same five models separately. `TimeSeriesSplit` preserves temporal order inside cross-validation. The primary scoring metric is negative RMSE; scikit-learn maximizes scores, so the negative value is used internally and converted back to a positive RMSE for reporting.
# 
# The grids are deliberately compact to keep execution manageable. You can expand them later if computing resources allow.

# In[40]:


tscv = TimeSeriesSplit(n_splits=3)

parameter_grids = {
    "Decision Tree": {
        "model__max_depth": [8, 16, None],
        "model__min_samples_split": [2, 10],
        "model__min_samples_leaf": [1, 4],
        "model__max_features": [1.0, "sqrt"]
    },
    "Random Forest": {
        "model__n_estimators": [150, 250],
        "model__max_depth": [16, None],
        "model__min_samples_split": [2, 10],
        "model__min_samples_leaf": [1, 3],
        "model__max_features": [1.0, "sqrt"]
    },
    "Gradient Boosting": {
        "model__n_estimators": [100, 200],
        "model__learning_rate": [0.05, 0.1],
        "model__max_depth": [2, 3],
        "model__min_samples_split": [2, 10],
        "model__min_samples_leaf": [1, 3]
    },
    "XGBoost": {
        "model__n_estimators": [150, 250],
        "model__learning_rate": [0.03, 0.1],
        "model__max_depth": [3, 6],
        "model__subsample": [0.8, 1.0],
        "model__colsample_bytree": [0.8, 1.0]
    },
    "LightGBM": {
        "model__n_estimators": [150, 250],
        "model__learning_rate": [0.03, 0.1],
        "model__max_depth": [-1, 10],
        "model__num_leaves": [15, 31],
        "model__subsample": [0.8, 1.0],
        "model__colsample_bytree": [0.8, 1.0]
    }
}

# subsample has an effect in LightGBM when subsample_freq is non-zero.
tuning_estimators = {
    "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
    "Random Forest": RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    "XGBoost": XGBRegressor(
        objective="reg:squarederror", random_state=RANDOM_STATE,
        n_jobs=-1, verbosity=0
    ),
    "LightGBM": LGBMRegressor(
        objective="regression", random_state=RANDOM_STATE,
        n_jobs=-1, verbosity=-1, subsample_freq=1
    )
}

grid_searches = {}
tuned_pipelines = {}
tuning_rows = {}
tuning_fit_times = {}


# In[41]:


# Tune the Decision Tree model with time-series cross-validation.
model_name = 'Decision Tree'
print(f"Tuning {model_name}...")
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", tuning_estimators[model_name])
])

grid = GridSearchCV(
    estimator=pipeline,
    param_grid=parameter_grids[model_name],
    scoring="neg_root_mean_squared_error",
    cv=tscv,
    refit=True,
    n_jobs=-1,
    verbose=1,
    return_train_score=False
)

start = time.time()
grid.fit(X_train, y_train)
tuning_fit_times[model_name] = time.time() - start

grid_searches[model_name] = grid
tuned_pipelines[model_name] = grid.best_estimator_
tuning_rows[model_name] = {
    "Best Parameters": grid.best_params_,
    "Best CV RMSE": -grid.best_score_
}
print(f"{model_name} tuning completed.")


# In[42]:


# Tune the Random Forest model with time-series cross-validation.
model_name = 'Random Forest'
print(f"Tuning {model_name}...")
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", tuning_estimators[model_name])
])

grid = GridSearchCV(
    estimator=pipeline,
    param_grid=parameter_grids[model_name],
    scoring="neg_root_mean_squared_error",
    cv=tscv,
    refit=True,
    n_jobs=-1,
    verbose=1,
    return_train_score=False
)

start = time.time()
grid.fit(X_train, y_train)
tuning_fit_times[model_name] = time.time() - start

grid_searches[model_name] = grid
tuned_pipelines[model_name] = grid.best_estimator_
tuning_rows[model_name] = {
    "Best Parameters": grid.best_params_,
    "Best CV RMSE": -grid.best_score_
}
print(f"{model_name} tuning completed.")


# In[43]:


# Tune the Gradient Boosting model with time-series cross-validation.
model_name = 'Gradient Boosting'
print(f"Tuning {model_name}...")
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", tuning_estimators[model_name])
])

grid = GridSearchCV(
    estimator=pipeline,
    param_grid=parameter_grids[model_name],
    scoring="neg_root_mean_squared_error",
    cv=tscv,
    refit=True,
    n_jobs=-1,
    verbose=1,
    return_train_score=False
)

start = time.time()
grid.fit(X_train, y_train)
tuning_fit_times[model_name] = time.time() - start

grid_searches[model_name] = grid
tuned_pipelines[model_name] = grid.best_estimator_
tuning_rows[model_name] = {
    "Best Parameters": grid.best_params_,
    "Best CV RMSE": -grid.best_score_
}
print(f"{model_name} tuning completed.")


# In[44]:


# Tune the XGBoost model with time-series cross-validation.
model_name = 'XGBoost'
print(f"Tuning {model_name}...")
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", tuning_estimators[model_name])
])

grid = GridSearchCV(
    estimator=pipeline,
    param_grid=parameter_grids[model_name],
    scoring="neg_root_mean_squared_error",
    cv=tscv,
    refit=True,
    n_jobs=-1,
    verbose=1,
    return_train_score=False
)

start = time.time()
grid.fit(X_train, y_train)
tuning_fit_times[model_name] = time.time() - start

grid_searches[model_name] = grid
tuned_pipelines[model_name] = grid.best_estimator_
tuning_rows[model_name] = {
    "Best Parameters": grid.best_params_,
    "Best CV RMSE": -grid.best_score_
}
print(f"{model_name} tuning completed.")


# In[45]:


# Tune the LightGBM model with time-series cross-validation.
model_name = 'LightGBM'
print(f"Tuning {model_name}...")
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", tuning_estimators[model_name])
])

grid = GridSearchCV(
    estimator=pipeline,
    param_grid=parameter_grids[model_name],
    scoring="neg_root_mean_squared_error",
    cv=tscv,
    refit=True,
    n_jobs=-1,
    verbose=1,
    return_train_score=False
)

start = time.time()
grid.fit(X_train, y_train)
tuning_fit_times[model_name] = time.time() - start

grid_searches[model_name] = grid
tuned_pipelines[model_name] = grid.best_estimator_
tuning_rows[model_name] = {
    "Best Parameters": grid.best_params_,
    "Best CV RMSE": -grid.best_score_
}
print(f"{model_name} tuning completed.")


# ### 24.1 Best parameters and cross-validation RMSE
# 
# The best parameters are the combinations selected by cross-validation on the training data. The reported CV RMSE is the average validation error across the time-ordered folds. It is not the final test score.

# In[46]:


tuning_results = pd.DataFrame([
    {
        "Model": name,
        "Best Parameters": values["Best Parameters"],
        "Best CV RMSE": values["Best CV RMSE"]
    }
    for name, values in tuning_rows.items()
]).sort_values("Best CV RMSE")

display(tuning_results)


# ## 25. Tuned model evaluation
# 
# `GridSearchCV` refits the best configuration on the full training set because `refit=True`. We now evaluate each best estimator on the training data and the untouched chronological test data.

# In[47]:


tuned_predictions = {}
tuned_rows = []

for name, model in tuned_pipelines.items():
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    tuned_predictions[name] = {
        "train": train_pred,
        "test": test_pred
    }

    train_metrics = regression_metrics(y_train, train_pred)
    test_metrics = regression_metrics(y_test, test_pred)

    tuned_rows.append({
        "Model": name,
        "Train MAE": train_metrics["MAE"],
        "Test MAE": test_metrics["MAE"],
        "Train MSE": train_metrics["MSE"],
        "Test MSE": test_metrics["MSE"],
        "Train RMSE": train_metrics["RMSE"],
        "Test RMSE": test_metrics["RMSE"],
        "Train R2": train_metrics["R2"],
        "Test R2": test_metrics["R2"]
    })

tuned_results = pd.DataFrame(tuned_rows).sort_values("Test RMSE")
display(tuned_results.round(4))


# ## 26. Baseline versus tuned model comparison
# 
# This comparison checks whether tuning improved performance on the held-out test set. Tuning is not guaranteed to improve test metrics: a lower cross-validation error does not always translate into a lower test error.

# In[48]:


baseline_lookup = baseline_results.set_index("Model")
tuned_lookup = tuned_results.set_index("Model")

comparison = pd.DataFrame(index=baseline_lookup.index)
comparison.index.name = "Model"

comparison["Baseline Test RMSE"] = baseline_lookup["Testing RMSE"]
comparison["Tuned Test RMSE"] = tuned_lookup["Test RMSE"]
comparison["Baseline Test MAE"] = baseline_lookup["Testing MAE"]
comparison["Tuned Test MAE"] = tuned_lookup["Test MAE"]
comparison["Baseline Test R2"] = baseline_lookup["Testing R2"]
comparison["Tuned Test R2"] = tuned_lookup["Test R2"]

comparison["RMSE Improvement"] = (
    comparison["Baseline Test RMSE"] - comparison["Tuned Test RMSE"]
)
comparison["RMSE Improved?"] = comparison["RMSE Improvement"] > 0

display(comparison.reset_index().round(4))


# ## 27. Model performance visualizations
# 
# The following plots compare the five tuned models on the same test set. Lower MAE and RMSE are better; higher R-squared is generally better. The residual plots help identify systematic prediction errors.

# In[49]:


# 27.1 Test RMSE comparison
plot_data = tuned_results.sort_values("Test RMSE")
plt.figure(figsize=(10, 5))
sns.barplot(data=plot_data, x="Model", y="Test RMSE")
plt.title("Test RMSE Comparison – Tuned Models")
plt.xlabel("Regression model")
plt.ylabel("Test RMSE (rentals)")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()


# In[50]:


# 27.2 Test MAE comparison
plot_data = tuned_results.sort_values("Test MAE")
plt.figure(figsize=(10, 5))
sns.barplot(data=plot_data, x="Model", y="Test MAE")
plt.title("Test MAE Comparison – Tuned Models")
plt.xlabel("Regression model")
plt.ylabel("Test MAE (rentals)")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()


# In[51]:


# 27.3 Test R-squared comparison
plot_data = tuned_results.sort_values("Test R2", ascending=False)
plt.figure(figsize=(10, 5))
sns.barplot(data=plot_data, x="Model", y="Test R2")
plt.title("Test R-squared Comparison – Tuned Models")
plt.xlabel("Regression model")
plt.ylabel("Test R-squared")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()


# In[52]:


# Select the current lowest-test-RMSE model for diagnostic plots.
best_model_name = tuned_results.iloc[0]["Model"]
best_model = tuned_pipelines[best_model_name]
best_actual = y_test.to_numpy()
best_predicted = tuned_predictions[best_model_name]["test"]
residuals = best_actual - best_predicted


# In[53]:


# 27.4 Actual versus predicted
plt.figure(figsize=(7, 6))
sns.scatterplot(x=best_actual, y=best_predicted, alpha=0.45)
limits = [
    min(best_actual.min(), best_predicted.min()),
    max(best_actual.max(), best_predicted.max())
]
plt.plot(limits, limits, "r--", label="Perfect prediction")
plt.title(f"Actual vs Predicted – {best_model_name}")
plt.xlabel("Actual rentals")
plt.ylabel("Predicted rentals")
plt.legend()
plt.tight_layout()
plt.show()


# In[54]:


# 27.5 Residual distribution
plt.figure(figsize=(9, 5))
sns.histplot(residuals, bins=40, kde=True)
plt.axvline(0, color="red", linestyle="--", label="Zero error")
plt.title(f"Residual Distribution – {best_model_name}")
plt.xlabel("Residual (actual - predicted)")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()
plt.show()


# In[55]:


# 27.6 Residuals versus predicted
plt.figure(figsize=(9, 5))
sns.scatterplot(x=best_predicted, y=residuals, alpha=0.45)
plt.axhline(0, color="red", linestyle="--")
plt.title(f"Residuals vs Predicted – {best_model_name}")
plt.xlabel("Predicted rentals")
plt.ylabel("Residual")
plt.tight_layout()
plt.show()


# In[56]:


# 27.7 Training versus testing RMSE
rmse_comparison = tuned_results.melt(
    id_vars="Model",
    value_vars=["Train RMSE", "Test RMSE"],
    var_name="Dataset",
    value_name="RMSE"
)
plt.figure(figsize=(11, 5))
sns.barplot(data=rmse_comparison, x="Model", y="RMSE", hue="Dataset")
plt.title("Training vs Testing RMSE – Tuned Models")
plt.xlabel("Regression model")
plt.ylabel("RMSE (rentals)")
plt.xticks(rotation=20)
plt.legend(title="Data")
plt.tight_layout()
plt.show()

print("Model used for diagnostic plots:", best_model_name)


# ## 28. Feature importance and model interpretation
# 
# The five selected tree-based models expose feature importance through their fitted estimator. We extract the feature names after preprocessing so the one-hot encoded category columns are labelled correctly.
# 
# Feature importance measures how useful a feature was to the fitted model. It does not prove that the feature causes changes in bike demand.

# In[57]:


fitted_preprocessor = best_model.named_steps["preprocessor"]
fitted_estimator = best_model.named_steps["model"]

feature_names = fitted_preprocessor.get_feature_names_out()

if hasattr(fitted_estimator, "feature_importances_"):
    importances = fitted_estimator.feature_importances_
    importance_method = "Native tree feature importance"
else:
    # Fallback for estimators without native feature importance.
    permutation = permutation_importance(
        best_model,
        X_test,
        y_test,
        scoring="neg_root_mean_squared_error",
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    importances = permutation.importances_mean
    feature_names = X_test.columns.to_numpy()
    importance_method = "Permutation importance"

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
}).sort_values("Importance", ascending=False)

print("Importance method:", importance_method)
print("Top 10 important features:")
display(importance_df.head(10).round(5))

plt.figure(figsize=(10, 6))
top_features = importance_df.head(10).sort_values("Importance")
sns.barplot(data=top_features, x="Importance", y="Feature")
plt.title(f"Top 10 Feature Importances – {best_model_name}")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()


# ## 29. Final model comparison and ranking
# 
# We rank models using test RMSE first, then test MAE, then test R-squared. We also display cross-validation RMSE and the train-test RMSE gap to support the generalization assessment. The ranking is based on measured results, not a preselected winner.

# In[58]:


cv_lookup = pd.Series(
    {name: values["Best CV RMSE"] for name, values in tuning_rows.items()},
    name="Best CV RMSE"
)

ranking = tuned_results.copy()
ranking["Best CV RMSE"] = ranking["Model"].map(cv_lookup)
ranking["Train-Test RMSE Gap"] = (
    ranking["Test RMSE"] - ranking["Train RMSE"]
)

ranking = ranking.sort_values(
    ["Test RMSE", "Test MAE", "Test R2"],
    ascending=[True, True, False]
).reset_index(drop=True)

ranking.insert(0, "Rank", np.arange(1, len(ranking) + 1))
ranking["Final Observation"] = np.where(
    ranking["Train-Test RMSE Gap"] > ranking["Train RMSE"] * 0.5,
    "Larger train-test gap; inspect possible overfitting",
    "Train-test gap is comparatively smaller"
)

display(ranking[
    ["Rank", "Model", "Test RMSE", "Test MAE", "Test R2",
     "Best CV RMSE", "Train-Test RMSE Gap", "Final Observation"]
].round(4))


# ## 30. Best model selection
# 
# The model at rank 1 is the lowest-test-RMSE model under the stated ranking rule. We also inspect MAE, R-squared, cross-validation RMSE and the train-test gap before describing it as the most reliable candidate.

# In[59]:


best_model_name = ranking.loc[0, "Model"]
best_model = tuned_pipelines[best_model_name]
best_row = ranking.loc[0]

print("Best overall model:", best_model_name)
print(f"Test RMSE: {best_row['Test RMSE']:.3f}")
print(f"Test MAE:  {best_row['Test MAE']:.3f}")
print(f"Test R2:   {best_row['Test R2']:.4f}")
print(f"Best CV RMSE: {best_row['Best CV RMSE']:.3f}")
print(f"Train-Test RMSE gap: {best_row['Train-Test RMSE Gap']:.3f}")

if len(ranking) > 1:
    print("\nSecond-best model:", ranking.loc[1, "Model"])

print("\nMeasured fitting times (seconds):")
display(pd.DataFrame({
    "Baseline fit seconds": pd.Series(baseline_fit_times),
    "Grid-search total seconds": pd.Series(tuning_fit_times)
}).round(2))


# ## 31. Business interpretation
# 
# Translate the selected model's test metrics into operational language. MAE is the average absolute error in predicted hourly rentals. RMSE is also expressed in rentals, but penalizes large errors more strongly. R-squared describes the proportion of test-target variation explained by the model.
# 
# Do not claim that the model eliminates shortages or proves causal relationships. It provides demand estimates that can support staffing, bike redistribution and availability planning.

# In[60]:


best_test_mae = float(best_row["Test MAE"])
best_test_rmse = float(best_row["Test RMSE"])
best_test_r2 = float(best_row["Test R2"])

print(f"The selected model is {best_model_name}.")
print(
    f"On the chronological test period, its predictions have an MAE of "
    f"{best_test_mae:.2f} rentals. In practical terms, the absolute prediction "
    f"error averages about {best_test_mae:.0f} rentals per hour."
)
print(
    f"Its RMSE is {best_test_rmse:.2f} rentals. RMSE gives greater weight to "
    f"larger prediction errors, so occasional large misses affect this value more."
)
print(
    f"Its test R-squared is {best_test_r2:.3f}. This describes the proportion "
    f"of variation in test-period demand explained by the model."
)

print("\nBusiness use:")
print("- Forecast hourly demand to plan bike availability.")
print("- Identify likely high-demand periods for proactive redistribution.")
print("- Support operational staffing and maintenance planning.")
print("- Use demand estimates as one input to pricing and marketing decisions.")

print("\nLimitations to discuss:")
print("- Performance may change when weather, travel patterns or city conditions change.")
print("- The model is trained on the locations and period represented in this dataset.")
print("- Prediction errors may be larger during unusual events or demand spikes.")
print("- Feature importance is not evidence of causation.")
print("- A deployment would require monitoring, refreshed data and periodic retraining.")

print("\nPossible future improvements:")
print("- Add richer local weather and event information when available.")
print("- Monitor prediction error over time and retrain when performance degrades.")
print("- Validate the approach on a later period or another city.")


# ## 32. Save the best model and its metadata
# 
# We save the complete fitted pipeline, including preprocessing and the selected estimator. This is important because future input data must go through the same imputation and one-hot encoding steps.
# 
# We also save model metadata and demonstrate loading the pipeline and predicting from a row with the same original feature columns.

# In[61]:


MODEL_FILE = "best_bike_rental_model.pkl"
METADATA_FILE = "best_bike_rental_model_metadata.json"

joblib.dump(best_model, MODEL_FILE)

best_parameters = grid_searches[best_model_name].best_params_

metadata = {
    "project": "Bike-Sharing Rental Demand Prediction",
    "target": "cnt",
    "selected_model": best_model_name,
    "best_parameters": best_parameters,
    "test_metrics": {
        "MAE": best_test_mae,
        "RMSE": best_test_rmse,
        "R2": best_test_r2
    },
    "best_cross_validation_RMSE": float(best_row["Best CV RMSE"]),
    "training_rows": int(len(X_train)),
    "testing_rows": int(len(X_test)),
    "feature_columns": X_train.columns.tolist()
}

with open(METADATA_FILE, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4, default=str)

print("Saved model:", MODEL_FILE)
print("Saved metadata:", METADATA_FILE)


# In[ ]:




