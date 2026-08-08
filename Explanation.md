# Network Intrusion Detection — How This Works

Four machine learning models compared on CICIDS 2017, asking a specific
question: not which model is most accurate, but which model misses the
fewest attacks.

This file explains the pipeline, what the results mean, and what I got
wrong along the way.

## The Question

Accuracy is the wrong metric for intrusion detection.

In this dataset roughly 80% of traffic is benign. A model that labels
everything benign scores 80% and catches nothing. Worse, the two error
types are not equally costly. A false positive means an analyst wastes
ten minutes on a harmless connection. A false negative means an attack
reaches the network unnoticed.

So the question I set out to answer was: **which model minimises false
negatives, and is a simpler model safer to deploy than a complex one?**

## Pipeline

| Stage | What happens |
|---|---|
| Load | All CSVs in `data/` concatenated into one frame |
| Clean | Drop nulls, replace infinities, drop again |
| Label | Binary — 0 for BENIGN, 1 for any attack type |
| Split | 80/20, `random_state=42` |
| Scale | StandardScaler fit on train, applied to test |
| Train | Logistic Regression, Decision Tree, Random Forest, XGBoost |
| Tune | RandomizedSearchCV over XGBoost, 10 iterations, 3-fold |

`train.py` trains and saves all four models. `exp.py` loads the saved
models and produces charts and the tuned XGBoost.

The infinity handling is worth noting. CICIDS 2017 contains infinite
values in rate-based columns — flow bytes per second, for example, where
a flow lasted zero microseconds. `dropna()` alone does not catch these,
because infinity is a valid float. They have to be converted to NaN
first, then dropped.

## Results

| Model | Missed attacks | False negative rate |
|---|---|---|
| Logistic Regression | 17,353 | 15.53% |
| Decision Tree | 324 | 0.29% |
| Random Forest | 206 | 0.18% |
| XGBoost | 113 | 0.10% |

Out of 111,772 attacks in the test set.

The headline finding is the gap between the linear model and everything
else. Logistic Regression misses 153 times as many attacks as XGBoost.
Its accuracy of 94% sounds respectable and is close to useless here —
which is exactly the point the project set out to make.

The answer to "is a simpler model safer?" is no, not in this case. The
tree-based models are both more accurate and dramatically better at the
metric that matters.

## What I Got Wrong

### The charts do not use the predictions

This is the most important thing in this document.

Both scripts compute predictions for all four models. Then the chart
data is a hardcoded list:

```
missed_attacks = [17353, 324, 206, 113]
accuracy = [0.94, 0.9994, 0.9996, 0.9997]
```

Those figures are real. I read them off the printed confusion matrices
and typed them in. But nothing in the code derives them, which means:

- Change the data and the charts silently show old results
- Change a hyperparameter and the charts do not move
- Nobody can verify the numbers without rerunning by hand

The fix is to compute them from `confusion_matrix(y_test, y_pred)` and
index the false negative cell. That is a few lines, and it is the
difference between a chart and a screenshot.

**Lesson:** a number that appears in your output but is not computed by
your code will eventually be wrong, and you will not notice.

### The training script went missing

The repo shipped with four saved `.pkl` files and no code that created
them. `exp.py` calls `joblib.load()` on models that nothing in the
project trains.

Anyone cloning the repo hit a `FileNotFoundError` on the first run. The
README instructions said the pipeline would "train and evaluate all four
models," which it did not.

I recovered the original training script from my editor's local file
history and it is now committed as `notebooks/train.py`.

**Lesson:** in a machine learning project the training script is the
project. The models are its output, and output does not belong in a repo
without the code that produces it.

### The scaler is refit at evaluation time

`train.py` fits a StandardScaler and uses it. `exp.py` fits a *new*
StandardScaler on the same split, then feeds the result to models
trained against the first one.

This happens to work because the split seed is identical, so both
scalers see the same rows and learn the same parameters. It is correct
by coincidence, not by design. Change the seed or the data and the
models receive inputs scaled differently from those they were trained
on.

The scaler should be saved alongside the models and loaded, not refit.

### The README overstated results

The README claimed the tuned XGBoost missed 94 attacks. The charts in
`outputs/` show 113, which is the untuned model. The 94 came from a
tuning run whose output was never saved anywhere.

Two numbers for the same claim, in the same repository, and no code that
reproduces either.

## What This Analysis Cannot Tell You

**The accuracy figures are almost certainly inflated.** CICIDS 2017 is
known to contain duplicate records. This pipeline concatenates every CSV
and then splits randomly, so near-identical rows can land in both train
and test. A 99.97% score on a dataset with that property should raise
suspicion rather than confidence. A `duplicated().sum()` check before
splitting would establish how bad the leakage is.

**Binary labels hide the interesting failures.** Every attack type is
collapsed into class 1. That means the results say nothing about whether
the models are equally good at detecting DDoS and, say, a slow
infiltration — and the rare attack classes are exactly where detectors
usually fail.

**No temporal split.** CICIDS 2017 was captured over five days. Real
deployment means training on past traffic and detecting future traffic.
A random split lets the model see Friday's patterns while being tested
on Friday.

**No cross-validation on the main comparison.** Only the tuning run uses
cross-validation. The four headline results come from a single split.

**Rows were dropped, not counted.** The cleaning step drops nulls and
infinities without recording how many rows were lost or whether they
were disproportionately attacks. Dropping attack rows would flatter
every model.

## What I'd Fix First

1. Compute chart values from the confusion matrices
2. Save and load the scaler instead of refitting it
3. Check and report the duplicate rate before splitting
4. Correct the README to match the actual saved outputs
5. Try a temporal split and see how much the numbers fall

That fifth one is the interesting experiment. If the false negative gap
between Logistic Regression and XGBoost survives a temporal split, the
finding is solid. If it narrows sharply, the original result was mostly
measuring leakage.

## Running It

```bash
pip install pandas numpy scikit-learn xgboost matplotlib joblib
```

Download CICIDS 2017 from the Canadian Institute for Cybersecurity and
place the CSVs in `data/`.

```bash
python notebooks/train.py   # trains and saves the four models
python notebooks/exp.py     # loads models, makes charts, tunes XGBoost
```

`train.py` must run first. `exp.py` depends on the `.pkl` files it
produces.
