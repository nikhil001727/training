import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from sklearn.preprocessing import LabelEncoder

data = {
    "credit_score": [760, 620, 810, 580, 710, 690, 540, 740, 600, 790, 660, 720],
    "loan_amount": [15000, 25000, 30000, 20000, 12000, 18000, 22000, 10000, 16000, 35000, 14000, 24000],
    "employment": [
        "salaried",
        "salaried",
        "self_employed",
        "unemployed",
        "salaried",
        "self_employed",
        "unemployed",
        "salaried",
        "self_employed",
        "salaried",
        "salaried",
        "self_employed",
    ],
    "loan_status": [
        "approved",
        "rejected",
        "approved",
        "rejected",
        "approved",
        "approved",
        "rejected",
        "approved",
        "rejected",
        "approved",
        "approved",
        "approved",
    ],
}

df = pd.DataFrame(data)
print("Original DataFrame:")
print(df.head())
le_emp = LabelEncoder()
le_target = LabelEncoder()

df["employment"] = le_emp.fit_transform(df["employment"])
df["loan_status"] = le_target.fit_transform(df["loan_status"])

X = df[["credit_score", "loan_amount", "employment"]]
y = df["loan_status"]

print(X)                                                      
print(y)                                                     

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

model=RandomForestClassifier(n_estimators=100,criterion="gini")
model.fit(X_train,y_train)
print("success")
y_pred=model.predict(X_test)
print(confusion_matrix(y_test,y_pred))
print(classification_report(y_test,y_pred))
