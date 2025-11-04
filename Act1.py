import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

data = pd.read_csv("iris.csv")

print(data.head())
print(data.info())
print()
print("________________________________")

data["species"] = data["species"].replace({"setosa":0, "versicolor":1, "virginica":2})
print(data.info())

X=data.drop("species", axis = 1)
Y=data["species"]

from sklearn.model_selection import train_test_split
X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.2, random_state= 1)

from sklearn.tree import DecisionTreeClassifier
model=DecisionTreeClassifier(max_depth=3,random_state=1)
model.fit(X_train,Y_train)
Yprediction=model.predict(X_test)

from sklearn.metrics import accuracy_score
accuracy = accuracy_score(Yprediction,Y_test)
print(accuracy)
print("Accuracy:", (round(accuracy*100,1)),"%")


plt.subplot(221)
plt.scatter(data["petal_length"],data["species"], s=10, c="green", marker="o")

plt.subplot(222)
plt.scatter(data["petal_width"],data["species"], s=10,c="red",marker="o")

plt.subplot(223)
plt.scatter(data["sepal_length"],data["species"], s=10, c="yellow", marker="o")

plt.subplot(224)
plt.scatter(data["sepal_width"],data["species"], s=10,c="purple",marker="o")

plt.show()
