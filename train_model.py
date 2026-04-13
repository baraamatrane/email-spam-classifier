import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, accuracy_score
import joblib

def main():
    print("Loading dataset...")
    # Load the dataset
    df = pd.read_csv('email_spam.csv')
    
    # Handle missing values by replacing them with empty strings
    df.fillna('', inplace=True)
    
    # Combine title and text into a single feature
    # 'title' acts as subject, 'text' as body
    df['combined_text'] = df['title'] + " " + df['text']
    
    X = df['combined_text']
    y = df['type']
    
    print(f"Dataset loaded with {len(df)} records.")
    
    # Split the dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training model...")
    # Create a pipeline that first vectorizes the text via TF-IDF, then trains a Naive Bayes classifier
    model = make_pipeline(TfidfVectorizer(stop_words='english'), MultinomialNB())
    
    # Train the model
    model.fit(X_train, y_train)
    
    # Evaluate the model
    print("Evaluating model...")
    y_pred = model.predict(X_test)
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    
    # Save the model
    model_filename = 'spam_classifier.pkl'
    joblib.dump(model, model_filename)
    print(f"\nModel successfully saved to {model_filename}")

if __name__ == "__main__":
    main()
