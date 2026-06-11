import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# ── Load Data ──────────────────────────────
df = pd.read_csv('dataset/IMDB Dataset.csv')

print("Shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nFirst 5 rows:")
print(df.head())
print("\nSentiment distribution:")
print(df['sentiment'].value_counts())



# ── Text Cleaning ──────────────────────────────
def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)        # remove HTML tags
    text = re.sub(r'[^a-z\s]', '', text)    # remove punctuation
    text = re.sub(r'\s+', ' ', text).strip() # remove extra spaces
    return text

df['clean_review'] = df['review'].apply(clean_text)

# print("\nSample cleaned review:")
# print(df['clean_review'][0][:200])

# ── Encode Labels ──────────────────────────────
df['label'] = df['sentiment'].map({'positive': 1, 'negative': 0})

# ── Train Test Split ──────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    df['clean_review'], df['label'], test_size=0.2, random_state=42)

print(f"\nTraining size: {len(X_train)} | Testing size: {len(X_test)}")


# ── TF-IDF Vectorization ──────────────────────────────
tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1,2))
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print("TF-IDF matrix shape:", X_train_tfidf.shape)

# ── Model 1: Logistic Regression ──────────────────────────────
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_tfidf, y_train)
lr_pred = lr.predict(X_test_tfidf)
lr_acc = accuracy_score(y_test, lr_pred)
print("\n── Logistic Regression ──────────────────")
print(f"  Accuracy: {lr_acc:.4f}")
print(classification_report(y_test, lr_pred, target_names=['Negative', 'Positive']))

# ── Model 2: Naive Bayes ──────────────────────────────
nb = MultinomialNB()
nb.fit(X_train_tfidf, y_train)
nb_pred = nb.predict(X_test_tfidf)
nb_acc = accuracy_score(y_test, nb_pred)
print("\n── Naive Bayes ──────────────────────────")
print(f"  Accuracy: {nb_acc:.4f}")
print(classification_report(y_test, nb_pred, target_names=['Negative', 'Positive']))

# ── Model Comparison ──────────────────────────────
print("\n── Model Comparison ─────────────────────")
print(f"{'Model':<25} {'Accuracy':>10}")
print("-" * 37)
print(f"{'Logistic Regression':<25} {lr_acc:>10.4f}")
print(f"{'Naive Bayes':<25} {nb_acc:>10.4f}")

best = max([('Logistic Regression', lr_acc), ('Naive Bayes', nb_acc)], key=lambda x: x[1])
print(f"\nBest Model: {best[0]} with Accuracy = {best[1]:.4f}")


from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

# ── Confusion Matrix ──────────────────────────────
cm = confusion_matrix(y_test, lr_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Negative', 'Positive'])
disp.plot(cmap='Blues')
plt.title('Confusion Matrix - Logistic Regression')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
print("Confusion matrix saved as confusion_matrix.png")


from collections import Counter

# ── Graph 1: Sentiment Distribution ──────────────────────────────
plt.figure(figsize=(8,5))
df['sentiment'].value_counts().plot(kind='bar', color=['steelblue', 'coral'])
plt.title('Sentiment Distribution')
plt.xlabel('Sentiment')
plt.ylabel('Count')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('sentiment_distribution.png')
print("Saved: sentiment_distribution.png")

# ── Graph 2: Review Length Distribution ──────────────────────────────
df['review_length'] = df['review'].apply(lambda x: len(x.split()))

plt.figure(figsize=(10,5))
df[df['sentiment']=='positive']['review_length'].hist(bins=50, alpha=0.7, color='steelblue', label='Positive')
df[df['sentiment']=='negative']['review_length'].hist(bins=50, alpha=0.7, color='coral', label='Negative')
plt.title('Review Length Distribution')
plt.xlabel('Number of Words')
plt.ylabel('Count')
plt.legend()
plt.tight_layout()
plt.savefig('review_length.png')
print("Saved: review_length.png")

# ── Graph 3: Top 20 Most Common Words ──────────────────────────────
positive_words = ' '.join(df[df['sentiment']=='positive']['clean_review']).split()
negative_words = ' '.join(df[df['sentiment']=='negative']['clean_review']).split()

top_positive = Counter(positive_words).most_common(20)
top_negative = Counter(negative_words).most_common(20)

fig, axes = plt.subplots(1, 2, figsize=(16,6))

axes[0].barh([w[0] for w in top_positive], [w[1] for w in top_positive], color='steelblue')
axes[0].set_title('Top 20 Words - Positive Reviews')
axes[0].invert_yaxis()

axes[1].barh([w[0] for w in top_negative], [w[1] for w in top_negative], color='coral')
axes[1].set_title('Top 20 Words - Negative Reviews')
axes[1].invert_yaxis()

plt.tight_layout()
plt.savefig('top_words.png')




