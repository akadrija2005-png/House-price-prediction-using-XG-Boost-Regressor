# 🏠 House Price Prediction using XGBoost Regressor

A supervised machine learning project that estimates the sale price of a house from its size, quality, age, location and neighbourhood.

**Best result:** test R² of **0.894** with a mean absolute error of about **$66,100**.

---

## ❓ Problem Statement
Valuing a property by hand is complex and open to human bias. Overpricing can leave a house unsold, and underpricing loses money. This is a **continuous regression** problem: predict the value of `price`.

## 🎯 Objective
Build a non-linear gradient-boosted regression pipeline with `XGBRegressor` that captures interactions between features such as location, floor area and build grade, and gives automated price estimates.

---

## 📊 Dataset
**File:** `kc_house_data.csv` (King County house sales)

| Property | Value |
|---|---|
| Rows | 21,613 |
| Columns | 21 |
| Sale period | May 2014 to May 2015 |
| Zipcodes | 70 |
| Missing values | 0 |
| Duplicate rows | 0 |

### Column description
| Column | Meaning |
|---|---|
| `id` | Record identifier (not used for training) |
| `date` | Date of sale |
| `price` | **Target:** sale price |
| `bedrooms` | Number of bedrooms |
| `bathrooms` | Number of bathrooms (fractions mean partial bathrooms) |
| `sqft_living` | Interior living area |
| `sqft_lot` | Land area |
| `floors` | Number of floors |
| `waterfront` | 1 if the home has a waterfront view, else 0 |
| `view` | View rating, 0 to 4 |
| `condition` | Physical condition, 1 to 5 |
| `grade` | King County construction and design grade |
| `sqft_above` | Area excluding the basement |
| `sqft_basement` | Basement area |
| `yr_built` | Year of construction |
| `yr_renovated` | Year of renovation (0 = never) |
| `zipcode` | Postal code |
| `lat`, `long` | Latitude and longitude |
| `sqft_living15` | Average living area of the 15 nearest neighbours |
| `sqft_lot15` | Average lot area of the 15 nearest neighbours |

---

## 🧠 Concepts Used
- **Supervised regression:** learning a mapping from features to a numeric price.
- **Gradient boosting (XGBoost):** trees are built one after another, and each new tree corrects the errors left by the earlier ones.
- **Target encoding:** each zipcode is replaced by a price level learned from training data.
- **Robust scaling:** scaling with the median and interquartile range, which outliers affect less.
- **Cross-validation:** the training data is split into 5 folds to compare settings fairly.
- **Data leakage prevention:** nothing learned from test data is used in training.
- **SHAP:** shows how much each feature raised or lowered a prediction.

---

## 🛠️ Tech Stack
| Purpose | Tool | Version used |
|---|---|---|
| Language | Python | |
| Data handling | pandas, numpy | 3.0.5, 2.5.3 |
| Visualisation | matplotlib, seaborn | 3.11.2, 0.13.2 |
| Model | xgboost | 3.5.0 |
| Preprocessing, tuning, metrics | scikit-learn | 1.9.1 |
| Explainability | shap | 0.54.1 |
| Model saving | joblib | 1.6.0 |
| Environment | Jupyter Notebook / Google Colab | |

---

## 🔄 Project Workflow

```mermaid
flowchart TD
    A[Import libraries] --> B[Load kc_house_data.csv]
    B --> C[Data checks and fix 33-bedroom typo]
    C --> D[Exploratory Data Analysis]
    D --> E[Feature engineering]
    E --> F[Train-test split 80/20]
    F --> G[Target encoding and RobustScaler]
    G --> H[Compare 6 baseline models]
    H --> I[RandomizedSearchCV on XGBoost pipeline]
    I --> J[Evaluate and check residuals]
    J --> K[Feature importance and SHAP]
    K --> L[Save pipeline with joblib]
    L --> M[Predict price of a sample home]
```

| Step | What happens |
|---|---|
| 1. Load | Read the CSV and inspect shape, types and summary statistics |
| 2. Clean | Check missing and duplicate values, correct 33 bedrooms to 3 |
| 3. Explore | Study price, categories, sizes, location and neighbourhood |
| 4. Engineer | Create date, age, renovation, location and ratio features |
| 5. Split | 17,290 rows for training and 4,323 for testing |
| 6. Transform | Encode zipcode and scale features, fitted on training data |
| 7. Baseline | Train 6 models with default settings |
| 8. Tune | Try 50 XGBoost settings with 5-fold cross-validation |
| 9. Evaluate | MAE, MSE, RMSE, MAPE, R² and residual plots |
| 10. Explain | Feature importance, beeswarm, heatmap and waterfall plots |
| 11. Deploy-ready | Save the pipeline and predict from raw inputs |

---

## 🔍 Exploratory Data Analysis
All graphs use a **lavender, yellow, purple and violet** theme.

- Price is strongly **right-skewed**: a few luxury homes are very expensive.
- **Grade** shows the clearest relationship with price.
- **Waterfront** homes and homes with better views have higher median prices.
- **Condition** has a weak effect compared with grade.
- Price depends strongly on **location**. Zipcode 98039 has the highest median price.
- `sqft_living`, `sqft_above` and `sqft_basement` are collinear, since living area is the sum of the other two.

---

## ⚙️ Preprocessing and Feature Engineering
| New feature | How it is made |
|---|---|
| `sale_year`, `sale_month` | Taken from `date` |
| `house_age` | Sale year minus `yr_built` |
| `is_renovated` | 1 if `yr_renovated` is above 0 |
| `years_since_renovation` | Sale year minus renovation year, or house age if never renovated |
| `lat_bin`, `long_bin` | Coordinates rounded to 1 decimal |
| `living_to_lot_ratio` | `sqft_living` / `sqft_lot` |
| `bath_to_bed_ratio` | `bathrooms` / (`bedrooms` + 1) |
| `living_space_pct` | `sqft_above` / `sqft_living` |

`id`, `price`, `date`, `yr_built` and `yr_renovated` are removed from the inputs, leaving **26 features**.

---

## 🤖 Model Building

### Baseline comparison
| Model | Train R² | Test R² | Test MAE ($) | Test RMSE ($) | Test MAPE |
|---|---|---|---|---|---|
| **XGBoost** | 0.980 | **0.888** | 68,119 | 129,883 | 12.47% |
| Lasso | 0.795 | 0.786 | 104,410 | 179,881 | 20.20% |
| Linear Regression | 0.795 | 0.786 | 104,411 | 179,882 | 20.20% |
| Ridge | 0.795 | 0.786 | 104,406 | 179,896 | 20.19% |
| K-Neighbors | 0.883 | 0.782 | 91,472 | 181,529 | 15.97% |
| Decision Tree | 1.000 | 0.710 | 103,317 | 209,500 | 18.41% |

The Decision Tree is perfect on training data but weak on test data, which is **overfitting**.

### Hyperparameter tuning
`RandomizedSearchCV`, 50 combinations, 5-fold cross-validation, scored by R².

| Parameter | Best value |
|---|---|
| `n_estimators` | 800 |
| `max_depth` | 5 |
| `learning_rate` | 0.03 |
| `subsample` | 0.7 |
| `colsample_bytree` | 0.5 |
| `gamma` | 0 |
| `reg_alpha` | 0 |
| `reg_lambda` | 1 |

**Best cross-validation R²:** 0.9042

---

## 📈 Results
| Metric | Train | Test | Meaning |
|---|---|---|---|
| MAE | 48,111 | 66,101 | Average size of the error in dollars |
| MSE | 4.94 × 10⁹ | 1.60 × 10¹⁰ | Average squared error |
| RMSE | 70,250 | 126,540 | Error that penalises large mistakes more |
| MAPE | 10.29% | 12.09% | Average percentage error |
| R² | 0.962 | **0.894** | Share of price variation explained |

The gap between train and test shows **some overfitting**. Residuals are mostly near zero and spread out more for expensive homes.

---

## 💡 Model Explainability
Top features by XGBoost importance:

| Rank | Feature | Score |
|---|---|---|
| 1 | `grade` | 0.226 |
| 2 | `waterfront` | 0.116 |
| 3 | `sqft_living` | 0.115 |
| 4 | zipcode (encoded) | 0.081 |
| 5 | `lat_bin` | 0.065 |

SHAP analysis highlights zipcode, `grade`, `sqft_living` and `lat` as having the largest effect on predicted prices. `waterfront` applies to very few homes, so its average SHAP effect is small.

---

## 🏡 Sample Prediction
| Input | Value |
|---|---|
| Bedrooms / Bathrooms | 3 / 2.5 |
| Living area / Lot | 2,000 / 5,000 sq ft |
| Floors / Grade / Condition | 2 / 7 / 3 |
| Year built | 1990 |
| Zipcode | 98001 |
| Sale date | 1 May 2015 |

**Predicted price: $266,934.81**

For comparison, 56 similar homes sold in the same zipcode had a median price of $255,000.

Using the saved model (run after the notebook has defined `predict_house_price` and `sample_house`):

```python
price = predict_house_price(sample_house)
print(f"Predicted House Price: ${price:,.2f}")
```

---

## ▶️ How to Run

### Google Colab
1. Open [Google Colab](https://colab.research.google.com).
2. Choose **File → Upload notebook** and pick `House_Price_Prediction_XGBoost.ipynb`.
3. Upload `kc_house_data.csv` using the folder icon on the left.
4. Choose **Runtime → Run all**. The model search takes a few minutes.

### Local computer
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap joblib notebook
jupyter notebook House_Price_Prediction_XGBoost.ipynb
```
Keep the CSV in the same folder as the notebook. Other library versions may give slightly different numbers.

---

## 📁 Project Files
| File | Description |
|---|---|
| `House_Price_Prediction_XGBoost.ipynb` | Main notebook with code, outputs and graphs |
| `house_price_prediction_xgboost.py` | Same code as a Python script |
| `kc_house_data.csv` | Dataset |
| `house_price_model.pkl` | Saved pipeline, created when the code runs |
| `README.md` | Project documentation |

---

## ⚠️ Limitations and Future Work
**Limitations**
- Prices reflect 2014-15 sales, not today's market.
- The model applies only to the area covered by the data.
- Errors are larger for luxury homes.
- Interior condition, nearby schools and transport are not in the data.

**Future work**
- Train on log(price) to reduce the effect of very expensive homes.
- Add features such as school ratings and distance to the city centre.
- Compare with LightGBM and CatBoost.
- Build a web app with Streamlit.

---

## ✅ Conclusion
The tuned XGBoost pipeline gave the best result, with a test R² of 0.894. It clearly beat the linear models (about 0.786). Build quality, living area and location are the main drivers of house price.
