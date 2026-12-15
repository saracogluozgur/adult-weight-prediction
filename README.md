# Predicting adult weight from survey data

**Solo project by Ozgur Saracoglu**

**How much does a BMI category give away when estimating weight?** This Python project compares a regression ensemble with and without BMI information on the same held-out rows. The [one-page usage guide](docs/usage.pdf) walks through the experiment.

## Results on the 2020 NHIS assignment sample

The ensemble without BMI reduced test RMSE by **29.1%** compared with predicting the training mean. All models used the same 16,272 training rows and 4,068 held-out rows. Lower scores indicate smaller errors.

| Model | Train MSE (lb²) | Test MSE (lb²) | Test RMSE (lb) |
| --- | ---: | ---: | ---: |
| Training mean | — | 1552.42 | 39.40 |
| **Ensemble without BMI** | 659.86 | 780.18 | **27.93** |
| Ensemble with BMI features | 179.90 | 216.95 | 14.73 |

**Why the lowest error can mislead.** Among 20,243 records with usable height and BMI category, 99.9% of recorded categories matched those calculated from weight and height using 703 × pounds / inches² and cutoffs of 18.5, 25 and 30. When weight is unknown, its BMI category may be unavailable too. The BMI-assisted run measures the effect of this shortcut.

The assignment workbook contains 20,340 records and 617 columns matching the supplied variable list. The analysis excludes household ID (HHX), survey design fields (PPSU, PSTRAT) and sampling weights (WTFA_A). It treats 97 special height entries as missing. Three predictors had no observed training values and were skipped during imputation. Other numeric survey codes are retained as supplied because the variable list lacks value definitions.

These are unweighted results for one random split of the course sample. Observed weights range from 100 to 299 lb. Performance outside that range and on other populations is unknown.

## Quick start

Use Python 3.12 from the repository root on macOS or Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py --demo
python -m unittest
```

The demo uses 600 generated rows to check the workflow. To reproduce the results above, run the following command with the original assignment workbook (Python 3.12, pandas 2.2.2, scikit-learn 1.4.2).

## Run the assignment analysis

```bash
python train.py --data training_dataset.xlsx
```

Supply one row per person on the first worksheet. The original course workbook is excluded.

| Column | Meaning |
| --- | --- |
| WEIGHTLBTC_A | Target in pounds. Only numeric values above 0 and below 900 are retained. |
| HEIGHTTC_A | Height in inches. Codes 96–99 and 996–999 are treated as missing. |
| BMICAT_A | Optional. Use 1 for underweight, 2 for normal weight, 3 for overweight and 4 for obesity. Omit to skip the second run. |

Check the survey codebook first. Convert other variable-specific missing codes to blanks, remove identifiers and exclude any additional fields derived from weight. The script filters names containing WEIGHTLBTC_A, MAXWEIGHT_A or NOWWGTPRG_A and drops high-cardinality text fields. Review the remaining columns before interpreting scores.

## How it works

1. Split rows 80/20 using seed 42. Learn column selection, imputation, scaling and one-hot encoding from training rows.
2. Combine gradient boosting (60%), random forest (20%) and Ridge regression (20%). Keep these weights fixed for both runs.
3. For the optional comparison, encode the BMI category and assign approximate BMI values of 16.5, 21.7, 27.5 and 35.0. Estimate a weight proxy in pounds as approximate BMI × height in inches squared / 703.
4. Report mean squared error and its square root. A single split gives a preliminary estimate. With `--save weight.joblib`, refit the BMI-free pipeline on all eligible rows and write a new file.

## Predict on new rows

Run from the repository folder in the same environment. Keep the retained predictor names and types. Only load trusted joblib files.

```python
import joblib
import pandas as pd

model = joblib.load("weight.joblib")
rows = pd.read_excel("new_rows.xlsx")
rows["predicted_weight_lb"] = model.predict(rows)
print(rows["predicted_weight_lb"].head())
```
