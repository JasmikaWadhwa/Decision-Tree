
import pandas as pd
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

#importing dataset

iris = datasets.load_iris()
X = iris.data
y = iris.target
features = iris.feature_names
classes = iris.target_names

#Splitting the dataset

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

#Building the decision tree model

clf = DecisionTreeClassifier(max_depth=3, random_state=42)
clf.fit(X_train, y_train)

#Evaluate 

accuracy = clf.score(X_test, y_test)
print(f"Test set accuracy: {accuracy:.2f}")

#Visualize the decision tree

plt.figure(figsize=(12,8))
plot_tree(
    clf,
    feature_names=features,
    class_names=classes,
    filled=True,
    rounded=True
)
plt.title("Decision Tree Classifier - Iris Dataset")
plt.show()


