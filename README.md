# SMS Spam Detector – Cloud for AI

A machine learning app that tells you whether a text message is spam.
The project consists of two Docker containers:

1. **Training container**: trains a Naive Bayes model on a CSV of labelled messages and saves it as `model/model.joblib`.
2. **App container**: a Flask web app where you type a message and get "Spam" / "Not spam" with a percentage. It automatically uses the newest model, without a restart.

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
├── data/spam.csv          training data
├── model/                 trained model (created by the training container)
├── training/              Container 1: train.py, requirements.txt, Dockerfile
├── app/                   Container 2: app.py, templates/, requirements.txt, Dockerfile
└── train.ipynb            notebook used to explore the data and the model
```

## How to use

Requires Docker. Run all commands from the project folder (PowerShell).

**1. Train the model**
```powershell
docker build -t spam-training ./training
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/model:/app/model" spam-training
```

**2. Start the web app**
```powershell
docker build -t spam-app -f app/Dockerfile .
docker run -d --name spam-app -p 5000:5000 -v "${PWD}/model:/app/model:ro" spam-app
```
Open http://localhost:5000

**3. Retrain with new data**

Add rows to `data/spam.csv` (format: `spam,your message` or `ham,your message`) and run the training command from step 1 again.
The running app picks up the new model automatically on the next request (check with `docker logs spam-app`).

**Stop the app:** `docker stop spam-app` (start again with `docker start spam-app`)

## API

```
POST /api/predict
{"message": "You won a free prize!"}
{"label": "Spam", "percentage": 100.0}
```