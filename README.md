# SMS Spam Detector – Cloud for AI

A machine learning app that tells you whether a text message is spam.
The project covers the four parts of the assignment:

1. **Docker**: a training container and an app container that work together locally
2. **Cloud hosting**: the app container runs on AWS Lightsail
3. **SageMaker**: the data is stored in S3, and the model is trained and hosted in SageMaker
4. **CI/CD**: two GitHub Actions pipelines, one for the app and one for the data and model

## Dataset

[SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (UCI Machine Learning Repository) by T. A. Almeida and J. M. Gómez Hidalgo, 2011.
5,572 SMS messages labelled `ham` (normal) or `spam`.
The copy used here was downloaded from [justmarkham/pycon-2016-tutorial](https://github.com/justmarkham/pycon-2016-tutorial/blob/master/data/sms.tsv) and converted to CSV with the columns `label,message`.

## Model

- `CountVectorizer`: turns each message into word counts (English stop words removed)
- `MultinomialNB`: Naive Bayes classifier that learns how likely each word is in spam vs. normal messages
- Duplicates are removed, then 80% of the data is used for training and 20% for testing
- Result: about 98% accuracy, F1 score for spam about 0.93

## Project structure

```
├── .github/workflows/
│   ├── app-pipeline.yml     Pipeline 1: test, build and deploy the app
│   └── data-pipeline.yml    Pipeline 2: retrain, evaluate and deploy the model
├── app/                     Container 2: the web app
│   ├── app.py               Flask app (web page + /api/predict)
│   ├── templates/index.html
│   ├── test_app.py          tests used by Pipeline 1
│   ├── requirements.txt
│   └── Dockerfile
├── training/                Container 1: the training
│   ├── train.py             trains the model, saves model.joblib + metrics.json
│   ├── prepare.py           cleans the data (used by Pipeline 2)
│   ├── evaluate.py          quality gate: F1 must be at least 0.90 (used by Pipeline 2)
│   ├── requirements.txt
│   └── Dockerfile
├── sagemaker/               Part 3: notebook, train.py and inference.py for SageMaker
├── data/spam.csv            training data
├── model/                   trained model (created by the training container, not in Git)
└── train.ipynb              notebook used to explore the data and the model
```

## Part 1: Run locally with Docker

Requires Docker. Run all commands from the project folder (PowerShell).

**1. Train the model**
```powershell
docker build -t spam-training ./training
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/model:/app/model" spam-training
```
This writes `model/model.joblib`.

**2. Start the web app**
```powershell
docker build -t spam-app -f app/Dockerfile .
docker run -d --name spam-app -p 5000:5000 -v "${PWD}/model:/app/model:ro" spam-app
```
Open http://localhost:5000

**3. Retrain with new data**

Add rows to `data/spam.csv` (format: `spam,your message` or `ham,your message`) and run the training command from step 1 again.
Both containers share the `model/` folder. The app checks the model file's modification time on every request and loads the new model automatically, without a restart (check with `docker logs spam-app`).

**Stop the app:** `docker stop spam-app` (start again with `docker start spam-app`)

### API

```
POST /api/predict
{"message": "You won a free prize!"}
→ {"label": "Spam", "percentage": 100.0}
```

## Part 2: Hosting on AWS Lightsail

The app container runs on an AWS Lightsail container service (`spam-app`, Nano, region `eu-west-1`).
In the cloud there is no shared folder, so the model is copied into the image at build time (`COPY model/model.joblib` in `app/Dockerfile`).
Locally, the volume mounted on `/app/model` hides that copy, so automatic updates keep working.

Manual deployment (requires the AWS CLI and the `lightsailctl` plugin):
```powershell
aws lightsail create-container-service --service-name spam-app --power nano --scale 1
aws lightsail push-container-image --service-name spam-app --label spam-app --image spam-app:latest
```
Then create a deployment in the Lightsail console: container `app`, the pushed image, port 5000 (HTTP), public endpoint on port 5000, health check path `/`.
Pipeline 1 and Pipeline 2 now do this automatically.

## Part 3: SageMaker

- **Data:** `s3://spam-detector-velimir/data/spam.csv`
- **Training:** from a SageMaker notebook instance, with the SageMaker Python SDK v2 (`SKLearn` estimator, scikit-learn container `1.2-1`). The training script reads the data from S3 and the model is saved to `s3://spam-detector-velimir/model/.../model.tar.gz`.
  The account's training instance quota was 0, so the job runs in SageMaker **local mode** (`instance_type="local"`), which uses the same SageMaker container on the notebook instance. With quota, change it to `"ml.m5.xlarge"`.
- **Hosting:** a serverless endpoint `spam-endpoint`. `inference.py` defines `model_fn`, `input_fn`, `predict_fn` and `output_fn`.
- **Usage:** `predictor.predict({"message": "..."})` returns `{"label": "Spam", "percentage": ...}`.

See the `sagemaker/` folder for the notebook and both scripts.

## Part 4: CI/CD with GitHub Actions

Both pipelines use the AWS keys stored as GitHub secrets (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`). These keys belong to an IAM user that can only use Lightsail and the project's S3 bucket.
The approved production model is stored in S3 at `s3://spam-detector-velimir/production/model.joblib`.

### Pipeline 1: Application (`app-pipeline.yml`)

Trigger: every push to `main`.

1. **test**: download the production model, install the dependencies, run `pytest` (the page loads and a spam message is detected)
2. **deploy** (only if the tests passed): build the app image with the production model, push it to Lightsail, deploy the new version

### Pipeline 2: Data (`data-pipeline.yml`)

Trigger: every Monday at 03:00 UTC, or manually (Actions → Pipeline 2 - Data → Run workflow).

1. Extract the data from S3
2. Prepare the data (`prepare.py`: remove empty rows, invalid labels and duplicates)
3. Retrain the model with the training container
4. Evaluate: stop if the F1 score is below 0.90 (`evaluate.py`)
5. Save the model as the new production model in S3
6. Build the app image with the new model, push it and deploy it to Lightsail
7. Check the deployment: the new version is running and the live app classifies a spam message correctly

Both pipelines wait until no other Lightsail deployment is in progress before deploying.

**Updating the data:** upload a new version to S3, then run Pipeline 2.
```powershell
aws s3 cp data/spam.csv s3://spam-detector-velimir/data/spam.csv
```
