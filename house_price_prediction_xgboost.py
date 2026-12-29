# # House Price Prediction using XGBoost Regressor
# **Task type:** Supervised learning, continuous regression. **Target:** `price`
# 
# ## Problem Statement
# Valuing a house by hand is complex and open to human bias. An overpriced house stays unsold and an underpriced one loses money.
# 
# ## Objective
# Build a non-linear gradient-boosted regression pipeline with `XGBRegressor` that uses size, quality, time, location and neighbourhood features to estimate the sale price automatically.
# 
# ## Notebook Structure
# 1. Import libraries
# 2. Import the dataset
# 3. Exploratory Data Analysis
# 4. Data preprocessing and feature engineering
# 5. Model development
# 6. Model explainability
# 7. Inference pipeline for a sample home
# 
# *In Google Colab, upload `kc_house_data.csv` to the session before running.*

# ## 1. Import Necessary Libraries

# Run once if a library is missing (for example in a fresh environment)
# !pip install xgboost shap

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
import joblib
import shap
from IPython.display import display

from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split, RandomizedSearchCV, KFold
from sklearn.preprocessing import RobustScaler, TargetEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             mean_absolute_percentage_error, r2_score)

pd.set_option('display.max_columns', 50)

# ### Graph theme: lavender, yellow, purple and violet

LAVENDER, YELLOW, PURPLE, VIOLET = '#B497FF', '#FFD60A', '#8E2DE2', '#5A189A'
BG, INK = '#F6F1FF', '#2D0A57'
PALETTE = [PURPLE, YELLOW, LAVENDER, VIOLET]
CMAP = LinearSegmentedColormap.from_list('lav', ['#F1EAFF', LAVENDER, PURPLE, '#3C096C'])
DIVERGE = LinearSegmentedColormap.from_list('yv', ['#E0A800', YELLOW, '#FBF8FF', LAVENDER, VIOLET])

sns.set_theme(style='whitegrid', palette=PALETTE, rc={
    'figure.facecolor': BG, 'axes.facecolor': '#FFFFFF', 'axes.edgecolor': LAVENDER,
    'grid.color': '#E4D9FF', 'text.color': INK, 'axes.labelcolor': INK,
    'xtick.color': INK, 'ytick.color': INK, 'axes.titleweight': 'bold',
    'axes.titlesize': 13, 'figure.dpi': 100})

def cycle(n):
    """Return n theme colours, repeating the four main ones."""
    return [PALETTE[i % 4] for i in range(n)]

# ## 2. Import the Dataset
# | Group | Columns |
# |---|---|
# | Target | `price` |
# | Core dimensions | `bedrooms`, `bathrooms`, `floors` |
# | Square footage | `sqft_living`, `sqft_lot`, `sqft_above`, `sqft_basement` |
# | Quality and aesthetics | `waterfront` (0/1), `view` (0-4), `condition` (1-5), `grade` (King County scale) |
# | Time | `date` (sale date), `yr_built`, `yr_renovated` (0 = never) |
# | Location | `zipcode`, `lat`, `long` |
# | Neighbourhood | `sqft_living15`, `sqft_lot15` (15 nearest neighbours) |

house = pd.read_csv('kc_house_data.csv')
print(house.shape)
house.head()

house.info()

house.describe().T.round(2)

print('Missing values :', house.isnull().sum().sum())
print('Duplicate rows :', house.duplicated().sum())
print('Sale dates     :', house['date'].min()[:8], 'to', house['date'].max()[:8])
house[house['bedrooms'] > 11]

# One house is listed with **33 bedrooms** in a small living area. This is almost certainly a typing error for 3, so we correct it.

house.loc[house['bedrooms'] == 33, 'bedrooms'] = 3

# ## 3. Exploratory Data Analysis
# ### 3.1 Target variable: price

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
sns.histplot(house['price'] / 1e6, bins=60, color=PURPLE, ax=axes[0])
axes[0].axvline(house['price'].median() / 1e6, color=YELLOW, lw=3, label='Median')
axes[0].set(title='Distribution of price', xlabel='Price ($ million)'); axes[0].legend()
sns.histplot(np.log10(house['price']), bins=60, color=LAVENDER, ax=axes[1])
axes[1].set(title='Distribution of log10(price)', xlabel='log10(price)')
plt.tight_layout(); plt.show()
print(f"Skewness of price: {house['price'].skew():.2f}")

# Price is strongly right-skewed: most homes are moderately priced and a few luxury homes are very expensive.

# ### 3.2 Count of homes by category

cols = ['bedrooms', 'bathrooms', 'floors', 'view', 'condition', 'grade']
fig, axes = plt.subplots(3, 2, figsize=(18, 14))
for ax, col in zip(axes.ravel(), cols):
    counts = house[col].value_counts().sort_index()
    bars = ax.bar(counts.index.astype(str), counts.values, color=cycle(len(counts)))
    ax.bar_label(bars, fontsize=7)
    ax.set(title=f'{col} distribution', xlabel=col, ylabel='Count')
    ax.tick_params(axis='x', rotation=45)
plt.tight_layout(); plt.show()

top = house['yr_built'].value_counts().head(20)
plt.figure(figsize=(16, 5))
bars = plt.bar(top.index.astype(str), top.values, color=cycle(20))
plt.bar_label(bars)
plt.title('Top 20 construction years'); plt.xlabel('yr_built'); plt.ylabel('Count')
plt.xticks(rotation=45); plt.show()

# ### 3.3 Continuous size attributes

size_cols = ['sqft_living', 'sqft_lot', 'sqft_above', 'sqft_basement', 'sqft_living15', 'sqft_lot15']
fig, axes = plt.subplots(3, 2, figsize=(16, 11))
for i, (ax, col) in enumerate(zip(axes.ravel(), size_cols)):
    sns.histplot(house[col], bins=40, color=PALETTE[i % 4], ax=ax)
    ax.set_title(f'Histogram of {col}')
    if 'lot' in col:
        ax.set_yscale('log'); ax.set_ylabel('Count (log scale)')
plt.tight_layout(); plt.show()

# ### 3.4 Price against quality, views and layout

cols = ['bedrooms', 'bathrooms', 'floors', 'waterfront', 'view', 'condition', 'grade']
for col in cols:
    plt.figure(figsize=(16, 5))
    n = house[col].nunique()
    sns.boxplot(data=house, x=col, y='price', hue=col, palette=cycle(n), legend=False,
                flierprops={'marker': '.', 'markeredgecolor': LAVENDER})
    plt.ylim(0, 4_000_000)
    plt.title(f'Price vs {col} (axis limited to $4M)'); plt.xticks(rotation=45)
    plt.show()
    print(house.groupby(col)['price'].agg(['count', 'median']).T.round(0))

# **Reading the box plots**
# - **Bedrooms and bathrooms:** price generally rises with more rooms, but groups with very few homes are unreliable.
# - **Floors:** the relationship is not a straight line.
# - **Waterfront and view:** waterfront homes and homes with the best views have clearly higher median prices.
# - **Condition:** a weak effect compared with grade.
# - **Grade:** the clearest pattern, with price rising steadily as construction quality improves.

# ### 3.5 Location: latitude, longitude and zipcode

plt.figure(figsize=(11, 8))
order = house.sort_values('price')
sc = plt.scatter(order['long'], order['lat'], c=np.log10(order['price']), cmap=CMAP, s=4)
plt.colorbar(sc, label='log10(price)')
plt.title('Where the expensive homes are'); plt.xlabel('long'); plt.ylabel('lat')
plt.show()

zip_med = house.groupby('zipcode')['price'].median().sort_values(ascending=False)
fig, axes = plt.subplots(1, 2, figsize=(17, 5))
(zip_med.head(10) / 1e3).plot(kind='bar', color=PURPLE, ax=axes[0], title='10 costliest zipcodes')
(zip_med.tail(10) / 1e3).plot(kind='bar', color=YELLOW, ax=axes[1], title='10 cheapest zipcodes')
for ax in axes: ax.set_ylabel('Median price ($ thousand)')
plt.tight_layout(); plt.show()

# ### 3.6 Neighbourhood benchmarks

fig, axes = plt.subplots(2, 2, figsize=(16, 10))
for i, (ax, col) in enumerate(zip(axes.ravel(), ['sqft_living', 'sqft_living15', 'sqft_lot', 'sqft_lot15'])):
    ax.scatter(house[col], house['price'] / 1e6, s=5, alpha=0.4, color=[PURPLE, VIOLET, '#E0A800', LAVENDER][i])
    ax.set(title=f'Price vs {col}', xlabel=col, ylabel='Price ($ million)')
    if 'lot' in col: ax.set_xscale('log')
plt.tight_layout(); plt.show()
house[['price', 'sqft_living', 'sqft_living15', 'sqft_lot', 'sqft_lot15']].corr()['price'].round(3)

# ## 4. Data Preprocessing and Feature Engineering
# All feature engineering is written as **one function**, so training and inference are treated in exactly the same way.
# 
# - **Temporal:** `sale_year` and `sale_month` from `date`
# - **Age:** `house_age` and `years_since_renovation`, measured at the time of sale, plus an `is_renovated` flag
# - **Spatial:** `lat_bin` and `long_bin` (roughly 11 km north-south). Exact `lat` and `long` are also kept
# - **Ratios:** living-to-lot, bath-to-bed and above-ground share

def engineer_features(df):
    df = df.copy()
    sale = pd.to_datetime(df['date'], format='%Y%m%dT%H%M%S')
    df['sale_year'] = sale.dt.year
    df['sale_month'] = sale.dt.month

    df['house_age'] = (df['sale_year'] - df['yr_built']).clip(lower=0)
    df['is_renovated'] = (df['yr_renovated'] > 0).astype(int)
    since = (df['sale_year'] - df['yr_renovated']).clip(lower=0)
    df['years_since_renovation'] = np.where(df['is_renovated'] == 1, since, df['house_age'])

    df['lat_bin'] = df['lat'].round(1)
    df['long_bin'] = df['long'].round(1)

    df['living_to_lot_ratio'] = df['sqft_living'] / df['sqft_lot'].replace(0, 1)
    df['bath_to_bed_ratio'] = df['bathrooms'] / (df['bedrooms'] + 1)
    df['living_space_pct'] = df['sqft_above'] / df['sqft_living'].replace(0, 1)

    return df.drop(columns=['id', 'date', 'price', 'yr_built', 'yr_renovated'], errors='ignore')

X = engineer_features(house)
y = house['price']
print(X.shape)
X.head()

# ### 4.1 Train-test split (80 / 20)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)

# ### 4.2 Zipcode target encoding and feature scaling
# `zipcode` is a label, not a quantity, so it is replaced by a price level learned for that zipcode.
# 
# This encoder is fitted **only on training data**. Calculating zipcode average prices on the full dataset would let test prices leak into the features and make the test score look better than it really is.
# 
# `RobustScaler` uses the median and interquartile range, so outliers affect it less. Tree models do not need scaling, but it helps the linear and KNN models used for comparison.

numeric_cols = [c for c in X.columns if c != 'zipcode']

def make_preprocessor():
    ct = ColumnTransformer([
        ('zip', Pipeline([('encode', TargetEncoder(target_type='continuous', random_state=42)),
                          ('scale', RobustScaler())]), ['zipcode']),
        ('num', RobustScaler(), numeric_cols)],
        verbose_feature_names_out=False)
    return ct.set_output(transform='pandas')

preprocessor = make_preprocessor()
X_train_p = preprocessor.fit_transform(X_train, y_train)
X_test_p = preprocessor.transform(X_test)
X_train_p = X_train_p.rename(columns={'zipcode': 'zipcode_encoded'})
X_test_p = X_test_p.rename(columns={'zipcode': 'zipcode_encoded'})
X_train_p.head()

plt.figure(figsize=(18, 12))
sns.heatmap(X_train_p.corr(), cmap=DIVERGE, center=0, annot=True, fmt='.2f', annot_kws={'size': 7})
plt.title('Training feature correlation matrix'); plt.show()

# `sqft_living`, `sqft_above` and `sqft_basement` are collinear (living = above + basement). Linear model coefficients become unstable with this, but tree splits handle it well, so the columns are kept.

# ## 5. Model Development
# ### 5.1 Evaluation function (MAE, MSE, RMSE, MAPE, R2)

def evaluate_model(true, predicted):
    mse = mean_squared_error(true, predicted)
    return {'MAE': mean_absolute_error(true, predicted),
            'MSE': mse,
            'RMSE': np.sqrt(mse),
            'MAPE %': mean_absolute_percentage_error(true, predicted) * 100,
            'R2': r2_score(true, predicted)}

# ### 5.2 Baseline models

models = {
    'Linear Regression': LinearRegression(),
    'Lasso': Lasso(),
    'Ridge': Ridge(),
    'K-Neighbors Regressor': KNeighborsRegressor(),
    'Decision Tree': DecisionTreeRegressor(random_state=42),
    'XGBoost Regressor': XGBRegressor(random_state=42),
}
rows = []
for name, model in models.items():
    model.fit(X_train_p, y_train)
    tr = evaluate_model(y_train, model.predict(X_train_p))
    te = evaluate_model(y_test, model.predict(X_test_p))
    rows.append({'Model': name,
                 **{f'Train {k}': v for k, v in tr.items() if k != 'MSE'},
                 **{f'Test {k}': v for k, v in te.items() if k != 'MSE'}})
results_df = pd.DataFrame(rows).set_index('Model').sort_values('Test R2', ascending=False)
results_df.round(3)

fig, axes = plt.subplots(1, 4, figsize=(22, 6))
for ax, metric in zip(axes, ['RMSE', 'MAE', 'MAPE %', 'R2']):
    results_df[[f'Train {metric}', f'Test {metric}']].iloc[::-1].plot(
        kind='barh', color=[LAVENDER, VIOLET], ax=ax, title=f'{metric} comparison')
    ax.set_ylabel('')
plt.tight_layout(); plt.show()

# XGBoost gives the best test results among these models. The Decision Tree scores almost perfectly on training data but much worse on test data, which is a sign of **overfitting**.

# ### 5.3 Hyperparameter optimisation with RandomizedSearchCV
# The search runs on a **pipeline**, so inside every cross-validation fold the zipcode encoder and scaler are fitted on that fold's training part only. It tries 50 random combinations with 5-fold CV (250 fits, a few minutes).

pipeline = Pipeline([('prep', make_preprocessor()),
                     ('model', XGBRegressor(random_state=42, n_jobs=-1))])

param_grid = {
    'model__n_estimators': [100, 200, 500, 800],
    'model__max_depth': [3, 5, 7, 10],
    'model__learning_rate': [0.03, 0.05, 0.1, 0.2],
    'model__subsample': [0.7, 0.8, 1.0],
    'model__colsample_bytree': [0.5, 0.7, 0.9],
    'model__gamma': [0, 0.1, 1],
    'model__reg_alpha': [0, 0.1, 1],
    'model__reg_lambda': [1, 1.5, 2],
}
search = RandomizedSearchCV(pipeline, param_grid, n_iter=50,
                            cv=KFold(5, shuffle=True, random_state=42),
                            scoring='r2', random_state=42, n_jobs=1, verbose=1)
search.fit(X_train, y_train)

print('Best parameters:')
for k, v in search.best_params_.items():
    print(f"  {k.replace('model__', '')}: {v}")
print(f'Best CV R2: {search.best_score_:.4f}')

# ### 5.4 Final model
# `best_estimator_` is already retrained on the full training set with the best parameters, so no values are typed in by hand.

best_pipeline = search.best_estimator_
train_pred = best_pipeline.predict(X_train)
test_pred = best_pipeline.predict(X_test)

final_scores = pd.DataFrame({'Train': evaluate_model(y_train, train_pred),
                             'Test': evaluate_model(y_test, test_pred)})
final_scores.style.format('{:,.4f}')

# ### 5.5 Residual diagnostics

residuals = y_test - test_pred
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
axes[0].scatter(y_test / 1e6, test_pred / 1e6, s=8, alpha=0.5, color=PURPLE)
lim = [0, y_test.max() / 1e6]
axes[0].plot(lim, lim, color=YELLOW, lw=3)
axes[0].set(title='Actual vs predicted', xlabel='Actual ($M)', ylabel='Predicted ($M)')
axes[1].scatter(test_pred / 1e6, residuals / 1e3, s=8, alpha=0.5, color=LAVENDER)
axes[1].axhline(0, color=VIOLET, lw=2)
axes[1].set(title='Residuals vs predicted', xlabel='Predicted ($M)', ylabel='Residual ($ thousand)')
sns.histplot(residuals / 1e3, bins=50, binrange=(-500, 500), color=YELLOW, ax=axes[2])
axes[2].set(title='Residual distribution', xlabel='Residual ($ thousand)', xlim=(-500, 500))
plt.tight_layout(); plt.show()

# Most residuals are close to zero. The spread grows as price rises, so the model is less certain about expensive homes.

# ## 6. Model Explainability
# ### 6.1 Feature importance

xgb_model = best_pipeline.named_steps['model']

def transform(X_raw):
    out = best_pipeline.named_steps['prep'].transform(X_raw)
    return out.rename(columns={'zipcode': 'zipcode_encoded'})

X_test_final = transform(X_test)
importance = pd.Series(xgb_model.feature_importances_, index=X_test_final.columns).sort_values()

plt.figure(figsize=(11, 9))
colors = [LAVENDER] * (len(importance) - 8) + [PURPLE] * 5 + [YELLOW] * 3
plt.barh(importance.index, importance.values, color=colors)
plt.title('XGBoost feature importance (yellow = top 3)'); plt.xlabel('Importance score')
plt.tight_layout(); plt.show()
importance.sort_values(ascending=False).head(8).round(3)

# ### 6.2 SHAP analysis
# SHAP shows how much each feature pushed a prediction **up or down**. Feature values below are on the scaled axis produced by `RobustScaler`.

explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer(X_test_final.iloc[:200])

shap.plots.beeswarm(shap_values, max_display=15, color=DIVERGE, show=False)
plt.title('SHAP beeswarm: impact on price'); plt.show()

# Each dot is one house. **Violet** means a high feature value and **yellow** a low one. Dots to the right raised the predicted price.

shap.plots.heatmap(shap_values, max_display=12, cmap=DIVERGE, show=False)
plt.title('SHAP heatmap: violet raises, yellow lowers'); plt.show()

ax = shap.plots.waterfall(shap_values[0], max_display=15, show=False)
# Recolour SHAP's default red/blue to the theme
from matplotlib.colors import to_hex
fig = plt.gcf()
def theme(colour):
    hex_ = to_hex(colour)
    return PURPLE if hex_ == '#ff0051' else '#E0A800' if hex_ == '#008bfb' else None
for axis in fig.axes:
    for patch in axis.patches:
        new = theme(patch.get_facecolor())
        if new: patch.set_color(new)
    for text in axis.texts:
        new = theme(text.get_color())
        if new: text.set_color(new)
# Hide SHAP's overlapping top label and show the value in the title instead
for axis in fig.axes[1:]:
    if axis.xaxis.get_ticks_position() == 'top':
        axis.xaxis.set_visible(False)
prediction = shap_values[0].base_values + shap_values[0].values.sum()
fig.axes[0].set_title(f'Waterfall: how one prediction is built (f(x) = ${prediction:,.0f})', pad=15)
plt.show()

# ## 7. Inference Pipeline: Price Prediction for a Sample Home
# ### 7.1 Save and load the pipeline
# The saved file holds the encoder, scaler and model together.

joblib.dump(best_pipeline, 'house_price_model.pkl')
loaded_model = joblib.load('house_price_model.pkl')
print('Saved and reloaded house_price_model.pkl')

# ### 7.2 Prediction function

def predict_house_price(input_data, model=loaded_model):
    """Raw property details (dict) -> estimated price."""
    features = engineer_features(pd.DataFrame([input_data]))
    features = features[numeric_cols + ['zipcode']]
    return float(model.predict(features)[0])

# ### 7.3 Sample home
# The training data covers sales from May 2014 to May 2015, so predictions are at **that period's price level**. The sample `date` is chosen inside that range.

sample_house = {
    'date': '20150501T000000',
    'bedrooms': 3, 'bathrooms': 2.5, 'sqft_living': 2000, 'sqft_lot': 5000,
    'floors': 2, 'waterfront': 0, 'view': 0, 'condition': 3, 'grade': 7,
    'sqft_above': 2000, 'sqft_basement': 0, 'yr_built': 1990, 'yr_renovated': 0,
    'zipcode': 98001, 'lat': 47.31, 'long': -122.27,
    'sqft_living15': 1800, 'sqft_lot15': 5000
}
price = predict_house_price(sample_house)
print(f'Predicted House Price: ${price:,.2f}')

similar = house[(house.zipcode == 98001) & (house.grade == 7) & house.sqft_living.between(1800, 2200)]
print(f'Check: median of {len(similar)} similar homes sold in 98001 = ${similar.price.median():,.0f}')

# ## Conclusion
# - The tuned XGBoost pipeline reaches a **test R2 of 0.894**, MAE of about **$66,100**, RMSE of about **$126,500** and MAPE of about **12.1%**.
# - It improves on the default XGBoost baseline (test R2 0.888) and clearly beats the linear models (about 0.786).
# - Training R2 (0.962) is higher than test R2 (0.894), so there is some overfitting.
# - **Key price drivers:** `grade`, `sqft_living` and location (`zipcode`, `lat`). `waterfront` ranks high in XGBoost importance, but it applies to very few homes, so its average SHAP effect is small.
# - **Limitations:** prices reflect 2014-15 sales, and errors are larger for luxury homes. A possible next step is to train on log(price).
