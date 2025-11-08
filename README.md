Got it. Here’s a **short and clean README** exactly following your steps:

---

# Spam & Ham Mail Prediction

A simple machine learning model to classify emails as spam or ham using logistic regression.

## 1. Mail Data

Download dataset: [Google Drive link](https://drive.google.com/file/d/1uzbhec5TW_OjFr4UUZkoMm0rpyvYdhZw/view?usp=sharing)

## 2. Data Preprocessing

* Load dataset
* Clean text (lowercase, remove punctuation)
* Vectorize text using `CountVectorizer` or `TfidfVectorizer`
* Encode labels (`spam`=1, `ham`=0)

## 3. Train & Test Split

```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X_vectors, y, test_size=0.2, random_state=42)
```

## 4. Logistic Regression Model

```python
from sklearn.linear_model import LogisticRegression
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)
```

## 5. Predict Mail

```python
def predict_mail(text):
    vect_text = vectorizer.transform([text])
    label = clf.predict(vect_text)[0]
    return 'spam' if label==1 else 'ham'
```

---

This is **minimal and straight to the point**, only covering your 5 steps.

If you want, I can also make a **ready-to-run Python file** that does all 5 steps automatically. Do you want me to do that?
