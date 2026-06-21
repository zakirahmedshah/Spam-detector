# Project 4: Spam Email/SMS Detector

Algorithm: Naive Bayes (MultinomialNB) with TF-IDF text features
Dataset: spam.csv — the real SMS Spam Collection dataset
(5,572 real text messages: 4,825 ham, 747 spam — originally from the UCI
Machine Learning Repository)
label: "ham" = not spam, "spam" = spam

## Files
- spam_detector.py — script version
- spam_detector.ipynb — notebook version (same steps, runs cell by cell)
- spam.csv — dataset (real messages, 2 columns: label, message)

## Setup in VS Code

1. Put all files in one folder, open the folder in VS Code.
2. Open a terminal in VS Code.
3. Install required libraries (skip if already installed):
   pip install pandas scikit-learn matplotlib
4. Run the script:
   python spam_detector.py
   OR open spam_detector.ipynb and run cells with Shift+Enter.

## What it does
1. Loads the dataset (5,572 real text messages).
2. Converts each message's text into numbers using TF-IDF
   (gives more weight to words that are distinctive/important).
3. Splits data into training (80%) and testing (20%) sets.
4. Trains a Naive Bayes model — a classic, fast algorithm for text classification.
5. Evaluates it using Accuracy and a Confusion Matrix (typically ~98% accurate).
6. Predicts Spam/Ham for 3 sample messages using a reusable function.
7. Shows the confusion matrix as a heatmap.

## Predict a new message
predict_message("any text you want to check")

Example:
predict_message("Win a free vacation now, click this link!")

## Note
No model is 100% accurate — this one occasionally misses a tricky spam
message. That is normal and expected; it's part of why evaluation metrics matter.

## Next step
Once this runs successfully, tell me and I will give you Project 5: Stock Price Prediction.
