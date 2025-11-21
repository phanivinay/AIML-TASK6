# Task 6: K-Nearest Neighbors (KNN) Classification
# Tools: Scikit-learn, Pandas, Matplotlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from matplotlib.colors import ListedColormap

# 1. Load Dataset
iris = load_iris()
X = iris.data
y = iris.target

# Convert to DataFrame for better understanding
df = pd.DataFrame(X, columns=iris.feature_names)
df['target'] = y
print("Dataset Loaded Successfully!")
print(df.head())

# 2. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 3. Normalize Features (Very important for KNN)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. Train KNN Model with different K values
accuracy_scores = []
k_values = range(1, 21)

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    pred = knn.predict(X_test)
    accuracy_scores.append(accuracy_score(y_test, pred))

# Best K
best_k = k_values[np.argmax(accuracy_scores)]
print(f"Best K value = {best_k}, Accuracy = {max(accuracy_scores):.4f}")

# 5. Train final model
knn_final = KNeighborsClassifier(n_neighbors=best_k)
knn_final.fit(X_train, y_train)
y_pred = knn_final.predict(X_test)

# 6. Evaluation
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 7. Visualize Accuracy vs K
plt.figure(figsize=(8, 5))
plt.plot(k_values, accuracy_scores, marker='o')
plt.xlabel("K value")
plt.ylabel("Accuracy")
plt.title("K vs Accuracy Plot")
plt.grid()
plt.show()


# 8. Decision Boundary Visualization (Using only 2 Features for plotting)
X_vis = df.iloc[:, [0, 1]].values  # sepal length, sepal width
y_vis = df['target'].values

X_vis = StandardScaler().fit_transform(X_vis)

x_train_vis, x_test_vis, y_train_vis, y_test_vis = train_test_split(
    X_vis, y_vis, test_size=0.3, random_state=42
)

knn_vis = KNeighborsClassifier(n_neighbors=best_k)
knn_vis.fit(x_train_vis, y_train_vis)

# Plot Decision Boundary
x_min, x_max = X_vis[:, 0].min() - 1, X_vis[:, 0].max() + 1
y_min, y_max = X_vis[:, 1].min() - 1, X_vis[:, 1].max() + 1

xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                     np.arange(y_min, y_max, 0.02))

Z = knn_vis.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.figure(figsize=(8, 6))
cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF'])
cmap_bold = ['red', 'green', 'blue']

plt.contourf(xx, yy, Z, alpha=0.4, cmap=cmap_light)

# Plot training points
for i, color in zip(range(3), cmap_bold):
    plt.scatter(X_vis[y_vis == i, 0], X_vis[y_vis == i, 1],
                label=iris.target_names[i], color=color)

plt.xlabel("Sepal Length (scaled)")
plt.ylabel("Sepal Width (scaled)")
plt.title("KNN Decision Boundary (K = {})".format(best_k))
plt.legend()
plt.show()
