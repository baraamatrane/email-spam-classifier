# Email Classification Project

This project contains a machine learning model designed to classify emails as either "spam" or "not spam". 

## Dataset
The dataset `email_spam.csv` consists of columns:
- `title`: The subject line of the email
- `text`: The body content of the email
- `type`: The label ("spam" or "not spam")

## Model Architecture
The project uses a traditional NLP approach via **scikit-learn**.
- **Vectorization**: `TfidfVectorizer` is used to convert the raw combined text output (title + body) into a sparse matrix of TF-IDF features. It ignores standard English stop words.
- **Classifier**: `MultinomialNB` (Multinomial Naive Bayes). This algorithm is highly effective and fast for text classification with discrete features like word counts and TF-IDF scores.

## Installation

Ensure you have Python installed. Then, install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Training the Model

To train the model from scratch and evaluate its performance against the test set, run:

```bash
python train_model.py
```

This will output the classification report (accuracy, precision, recall, f1-score) and save the trained pipeline to `spam_classifier.pkl`.

### Using the Model for Inference

Once `spam_classifier.pkl` is saved, you can load and use it in your applications like so:

```python
import joblib

# Load the saved model
model = joblib.load('spam_classifier.pkl')

# New emails to predict
new_emails = [
    "Congratulations! You've won a $1,000 gift card. Click here to claim your prize.",
    "Hi team, just a reminder that our weekly meeting is scheduled for 10 AM tomorrow."
]

# Predict
predictions = model.predict(new_emails)

for email, prediction in zip(new_emails, predictions):
    print(f"Prediction: {prediction} | Email: {email}")
```
