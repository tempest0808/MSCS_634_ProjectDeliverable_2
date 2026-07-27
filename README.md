# MSCS_634_ProjectDeliverable_2 — Regression Modeling and Performance Evaluation

**Name:** Richin Swaroop Dasari
**Course:** 2026 Summer - Advanced Big Data and Data Mining (MSCS-634-B01) - Second Bi-term
**Assignment:** Project Deliverable 2: Regression Modeling and Performance Evaluation

## Dataset

I used the **Medical Cost Personal Dataset** — 1,338 records of health insurance customers in the US, with age, sex, BMI, number of children, smoking status, and region as predictors, and yearly medical `charges` as the target. It's a well-known dataset for regression practice and fits the healthcare domain well. There was one duplicate row in the raw data, which I dropped during cleaning, leaving 1,337 records.

## Modeling Process

1. **Data preparation** — loaded the data, checked for missing values and duplicates (found and removed one duplicate), and looked at the distribution of `charges` (it's heavily right-skewed) and how it relates to BMI and smoking status.
2. **Feature engineering** — one-hot/binary-encoded the categorical columns (`sex`, `smoker`, `region`), then added:
   - a `bmi x smoker` interaction term (charges shoot up with BMI *only* for smokers — a plain linear model can't see that without an explicit interaction feature)
   - an `is_obese` flag (BMI ≥ 30)
   - `age_squared` (costs tend to accelerate with age)
   - an `age x bmi` interaction term
3. **Models built** (four total, well over the "at least two" requirement):
   - Baseline Multiple Linear Regression (raw encoded features only)
   - Multiple Linear Regression with the engineered features
   - Ridge Regression (engineered features, tuned across several alpha values)
   - Lasso Regression (engineered features, tuned across several alpha values)
4. **Evaluation** — MAE, MSE, RMSE, and R² on a held-out 20% test set for every model, plus 5-fold cross-validation across the full dataset to check that the results generalize and aren't just an artifact of one particular train/test split.

## Results

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Baseline Linear Regression | 4,177 | 5,956 | 0.807 |
| Engineered Linear Regression | 2,800 | 4,547 | 0.888 |
| Ridge (alpha=1) | 2,797 | 4,538 | 0.888 |
| Lasso (alpha=10) | 2,789 | 4,533 | 0.888 |

## Key Insights

- **Feature engineering mattered a lot more than which algorithm I used.** Just adding the BMI x smoker interaction and a couple of other engineered features took R² from about 0.81 to about 0.89 and cut RMSE by roughly a quarter — a bigger jump than anything regularization added on top.
- **Smoking status (especially combined with BMI) completely dominates medical charges** in this dataset. It has by far the largest coefficient in every model I fit.
- **Ridge and Lasso landed close to the engineered plain linear model.** With about a dozen features and 1,300+ rows, there wasn't much overfitting for regularization to actually fix — Ridge and Lasso mostly matched the plain model rather than clearly beating it, though Lasso did trim a few of the weaker region-related features at higher alpha.
- **Cross-validation backed up the single-split results.** The mean R² across 5 folds landed close to what I saw on the held-out test set for every model, and the spread across folds was reasonably tight — a good sign the models are picking up something real rather than getting lucky with one particular split.

## Challenges and Decisions

- **Log-transforming the target didn't work the way I expected.** Since `charges` is heavily right-skewed, I initially modeled `log(charges)` instead of raw charges, which is a common trick. But once I converted predictions back to dollars, the dollar-scale RMSE actually got *worse* (about 8,185 vs 4,547 for the same engineered features without the transform). This is a retransformation bias issue — minimizing squared error in log-space doesn't minimize squared error in dollar-space, and it ends up systematically underpredicting the small number of very expensive patients who dominate the dollar-scale error. Since the assignment specifically asks for RMSE/MAE/R² (naturally read in the original units), I dropped the log-transform and kept the target as raw charges.
- **Standardizing features before Ridge/Lasso.** Both penalize coefficients by size, so I standardized the engineered feature set first — otherwise a feature like `age_squared` (values in the thousands) would get penalized differently than something like `is_obese` (0 or 1) just because of its scale, not because it's actually more or less important.
- **Picking the alpha range to test.** I swept a fairly wide range (0.001 to 100) for both Ridge and Lasso to make sure I wasn't missing where performance peaked or dropped off — this dataset turned out to need very little regularization before it started hurting rather than helping.

## Contents

- `MSCS_634_ProjectDeliverable_2.ipynb` — the notebook with all the data exploration, feature engineering, modeling, evaluation, and plots.
- `insurance.csv` — the dataset used.
- `README.md` — this file.

## How to Run

1. Make sure `insurance.csv` is in the same folder as the notebook.
2. Open `MSCS_634_ProjectDeliverable_2.ipynb` in Jupyter Notebook or JupyterLab.
3. Run all cells top to bottom (`Kernel > Restart & Run All`).
4. Needs: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`.
