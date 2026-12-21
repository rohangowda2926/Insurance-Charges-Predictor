# Insurance Charges Predictor

A portfolio regression project using the
[Medical Cost Personal Datasets](https://www.kaggle.com/mirichoi0218/insurance)
sample. A FastAPI service loads a trained Gradient Boosting pipeline to
estimate the dataset's `charges` value from age, sex, BMI, children, smoking
status and region. This is a research demonstration, not an insurance quote,
clinical risk assessment or underwriting tool.

## Verified model result

[GitHub Actions run 50781593010](https://github.com/rohangowda2926/Insurance-Charges-Predictor/actions/runs/50781593010)
recomputed metrics from the committed `model.joblib` and `insurance.csv`
using the training script's 80/20 split (random state 42). The file hashes,
sample counts and exact results are recorded in
[`results/model_verification.json`](results/model_verification.json).

| Held-out model | R² | MAE | RMSE |
| --- | ---: | ---: | ---: |
| Median baseline | -0.0741 | 8641.98 | 12913.57 |
| Saved Gradient Boosting pipeline | **0.8795** | **2402.02** | **4325.87** |

The test set contains 268 rows. These values describe one split of this
public sample. They do not measure performance on real insurance customers,
calibration, fairness or changes in healthcare costs. Features associated
with a prediction are not causal explanations.

## Two different interfaces

- **FastAPI model**: `app/app/main.py` loads the saved Gradient Boosting
  pipeline and exposes `POST /predict`.
- **GitHub Pages static demo**: `docs/index.html` and `docs/static/app.js`
  use a hardcoded illustrative linear formula in the browser. Its displayed
  amount and bands are **not predictions from the trained model**. The static
  demo has no backend connection.

Do not compare a browser demo amount with the model's measured error. The
static display bands are arbitrary ranges of that illustrative amount, not
health or insurance risk categories.

## Run locally

Use Python 3.11 from the repository root:

```sh
git clone https://github.com/rohangowda2926/Insurance-Charges-Predictor.git
cd Insurance-Charges-Predictor
python -m venv .venv
# Activate the virtual environment, then:
pip install -r app/app/requirements.txt
python -m verification.check_model
cd app/app
uvicorn main:app --reload
```

Open http://127.0.0.1:8000 for the FastAPI page or
http://127.0.0.1:8000/docs for the API schema. Example request:

```json
{
  "age": 30,
  "sex": "male",
  "bmi": 25.0,
  "children": 2,
  "smoker": "no",
  "region": "southeast"
}
```

`POST /predict` returns `{"predicted_charge": ...}`. The trained artifact
is already committed. To retrain it, run `python train_model.py` from the
`ml/` directory, then rerun the model verification. Do not load untrusted
joblib files.

## Repository notes

- `ml/insurance.csv` and `ml/train_model.py`: sample data and training.
- `app/app/`: API, template, assets and saved model.
- `verification/check_model.py`: repeatable artifact and holdout check.
- `notebooks/`: exploratory plots and analysis.
- `docs/`: separate static Pages demonstration.
- `aws/` and `render.yaml`: historical deployment configurations;
  current service availability is not verified here.

There is no repository `LICENSE` file. The dataset's terms are described on
its source page; do not assume the project code has an MIT license.
