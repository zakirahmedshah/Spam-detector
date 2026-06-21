"""
PROJECT 4: Spam Email/SMS Detector
Algorithm: Naive Bayes (with TF-IDF text features)
Dataset: SMS Spam Collection (real data, 5,572 real text messages)
Goal: Predict whether a message is Spam or Ham (not spam).
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt

# -----------------------------
# Step 1: Load the dataset
# -----------------------------
data = pd.read_csv("spam.csv")
print("First 5 rows of data:")
print(data.head())
print(f"\nDataset shape: {data.shape}")
print(data["label"].value_counts())

# -----------------------------
# Step 2: Select features (X) and target (y)
# X is raw text. We turn text into numbers using TF-IDF.
# -----------------------------
X = data["message"]
y = data["label"]

# -----------------------------
# Step 3: Split into training and testing sets
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Step 4: Convert text into numbers (TF-IDF)
# TF-IDF scores each word by how important it is in a message.
# -----------------------------
vectorizer = TfidfVectorizer(stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# -----------------------------
# Step 5: Create and train the model
# -----------------------------
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# -----------------------------
# Step 6: Make predictions on test data
# -----------------------------
predictions = model.predict(X_test_vec)

# -----------------------------
# Step 7: Evaluate the model
# -----------------------------
accuracy = accuracy_score(y_test, predictions)
cm = confusion_matrix(y_test, predictions, labels=["ham", "spam"])

print(f"\nAccuracy: {accuracy:.2f}")
print("Confusion Matrix:")
print(cm)

# -----------------------------
# Step 8: Predict for any new message (easy to reuse)
# -----------------------------
def predict_message(text):
    text_vec = vectorizer.transform([text])
    result = model.predict(text_vec)[0]
    print(f'"{text}" -> {result.upper()}')
    return result

# To check a new message, just call the function with any text:
predict_message("Congratulations! You have won a free iPhone. Click here to claim now!")
predict_message("Hey, are we still meeting for lunch tomorrow?")
predict_message("URGENT: Your account has been suspended. Verify your details immediately.")

# -----------------------------
# Step 9: Visualize the confusion matrix
# -----------------------------
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks([0, 1], ["Ham", "Spam"])
plt.yticks([0, 1], ["Ham", "Spam"])
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i][j], ha="center", va="center")
plt.colorbar()
plt.show()
