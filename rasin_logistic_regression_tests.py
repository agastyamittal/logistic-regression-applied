import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib as plt
from logistic_regression import LogisticRegression
import pandas as pd
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("Raisin_Dataset.csv")

X = data[["Area", "MajorAxisLength", "MinorAxisLength", "Eccentricity", "ConvexArea", "Extent", "Perimeter"]].to_numpy()
scaler = StandardScaler()
X = scaler.fit_transform(X)
y_temp = data[["Class"]].to_numpy()
y = np.array([0 if i == "Kecimen" else 1 for i in y_temp])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1234)

def accuracy(y_true, y_pred):
    accuracy = np.sum(y_true == y_pred) / len(y_true)
    return accuracy

reg = LogisticRegression(lr=0.001, n_iters=1000)
reg.fit(X_train, y_train)
predictions = reg.predict(X_test)
print("Accuracy: ", accuracy(y_test, predictions))