# Dataset notes

This project includes `ml/insurance.csv`, corresponding to the
[Medical Cost Personal Datasets](https://www.kaggle.com/mirichoi0218/insurance)
sample. The source page describes the columns and dataset terms. The committed
file has 1,338 rows; its SHA-256 is recorded in
[`results/model_verification.json`](results/model_verification.json) so the
reported score can be tied to the exact bytes used.

| Column | Meaning in the source sample |
| --- | --- |
| `age` | Age of the primary beneficiary |
| `sex` | Recorded female/male category |
| `bmi` | Body mass index |
| `children` | Covered dependents |
| `smoker` | Recorded smoking category |
| `region` | One of four US regions |
| `charges` | Individual medical costs billed by health insurance |

The project treats `charges` as a regression target. One-hot encoding of
`sex`, `smoker` and `region` is fitted within the training pipeline; age,
BMI and children are numeric inputs. The training script uses a random 80/20
split with random state 42.

This is a small public teaching dataset. It does not establish how any real
insurer prices coverage, whether a feature is legally permissible in a given
jurisdiction, or whether the model is fair across groups. Observed differences
between categories are associations, not causal effects. Use the README's
verified holdout metrics for this exact repository artifact; inspect data
quality and subgroup behavior before any broader use.
