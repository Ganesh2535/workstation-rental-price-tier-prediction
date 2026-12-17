# Workstation Rental Price Tier Prediction

Predicting the price tier (1–4) of workstation rental listings from tabular data, built for a Kaggle competition scored on **Macro F1**.

The final model combines a multiclass LightGBM with an ordinal approach that treats the tiers as *ordered*. It reaches **0.753 Macro F1** on a 20% stratified hold-out, against 0.639 for a logistic regression baseline.

## Results

All models are scored on the same 55,950-row validation split.

| Model | Accuracy | Macro F1 |
|---|---|---|
| Logistic Regression | 0.6473 | 0.6390 |
| Random Forest | 0.7012 | 0.6937 |
| LightGBM (baseline) | 0.7113 | 0.7066 |
| LightGBM (tuned) | 0.7297 | 0.7259 |
| Weighted multiclass LightGBM | – | 0.7446 |
| Cumulative ordinal LightGBM | – | 0.7530 |
| **Ordinal + weighted multiclass blend (65/35)** | **0.7543** | **0.7532** |

Nearly all of the final score comes from the ordinal model. Blending adds only 0.0002, which is too small to count as a real improvement.

Per-tier performance of the blend:

| Tier | Precision | Recall | F1 |
|---|---|---|---|
| 1 | 0.842 | 0.844 | 0.843 |
| 2 | 0.706 | 0.738 | 0.722 |
| 3 | 0.624 | 0.629 | 0.627 |
| 4 | 0.849 | 0.797 | 0.822 |

The outer tiers are the easiest to identify. Tier 3 is the hardest for every model tested.

## Dataset

| | Rows | Columns |
|---|---|---|
| Train | 279,746 | 60 |
| Test | 114,538 | 59 |

- **Target:** `price_tier`, fairly balanced (23.9% / 29.1% / 21.7% / 25.2%).
- **Features:** operator profile, location, capacity, facilities, rental terms, availability and reviews.
- **Missing values:** `borough` is 76.7% missing. Review scores are 19.4% missing, and every listing without an overall score has zero reviews, so a missing score means "no history", not "bad rating".

The data belongs to the Kaggle competition and is not included in this repository.

## Approach

**1. Feature engineering (60 columns → 277 features)**

- Facility count and one indicator column per facility code
- Operator tenure in months, and the gap between platform age and active age
- Review recency, growth and rate, plus the average, minimum, maximum and range of the scores
- Calendar parts from the snapshot dates, and days since the first and last review
- Rental-term ranges and log transforms, seats per workstation, booked load per seat
- Latitude/longitude interaction terms
- Missing-value indicators

**2. Baselines and tuning**

Three models share one scikit-learn pipeline (imputation, scaling, one-hot encoding). LightGBM was then tuned with `RandomizedSearchCV` (6 candidates, 3-fold stratified CV, best CV Macro F1 0.7209).

**3. Cumulative ordinal model**

Three binary LightGBM models estimate P(tier > 1), P(tier > 2) and P(tier > 3). The probabilities are adjusted so they never increase with the threshold, then differenced to give one probability per tier.

**4. Final submission**

The ordinal models and a multiclass LightGBM (Tier 3 weighted 1.3×) were retrained on all training rows with 3,000 trees each. Their probabilities were blended 65/35.

## Limitations

- **The blend gives almost no gain.** The 65/35 weight was not tuned systematically, and the ordinal model alone performs about the same with a simpler setup.
- **Scores come from a single split.** The multiclass and ordinal models also used that split to choose their best iteration, so their scores may be slightly optimistic. K-fold validation would be more reliable.
- **The final multiclass model trains longer than validation suggested.** Validation peaked at 1,795 trees, but the submission model uses 3,000.
- **The search was small.** Only 6 hyperparameter combinations were tried.

## How to run

**On Kaggle (recommended):** import the notebook, attach the *Workstation Rental Price Tier Prediction* competition data, and choose Run All. The recorded run took about 59 minutes. LightGBM tries the GPU first and falls back to CPU.

**Locally:**

```bash
pip install numpy pandas matplotlib seaborn scikit-learn lightgbm jupyter
jupyter notebook workstation-rental-price-tier-prediction.ipynb
```

Download the competition data from Kaggle, then change the three CSV paths near the top of the notebook and the `/kaggle/working/submission.csv` output path near the end.

## Repository contents

```
├── README.md
└── workstation-rental-price-tier-prediction.ipynb   # EDA, features, models, submission
```

## Tools

Python, pandas, NumPy, scikit-learn, LightGBM, Matplotlib, Seaborn

## Author

**Ganesh Shinde**
