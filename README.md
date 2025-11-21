# AIML-TASK6
📘 Task 6 – K-Nearest Neighbors (KNN) Classification

This project implements the K-Nearest Neighbors (KNN) classification algorithm using Python, Scikit-learn, Pandas, and Matplotlib.
The goal is to understand how instance-based learning works and how KNN can be used for solving classification problems.
The Iris dataset is used for training, evaluation, and visualization.

🔍 1. Introduction

K-Nearest Neighbors (KNN) is a supervised learning algorithm that classifies samples based on the majority vote of their closest neighbors.
It is simple, effective, and widely used for pattern recognition, recommendation systems, and classification tasks.

This project explores:

How KNN works

How to choose the best value of K

Importance of feature normalization

Model evaluation metrics

Visual representation using plots

🎯 2. Objectives

Implement the KNN classifier using Scikit-learn

Normalize features for better performance

Try different values of K (1–20)

Evaluate model accuracy

Visualize accuracy trends and decision boundaries

Understand instance-based learning and distance metrics

🛠️ 3. Tools & Technologies Used
Tool / Library	Purpose
Python 3.x	Programming Language
NumPy	Mathematical Operations
Pandas	Data Handling
Scikit-learn	Machine Learning
Matplotlib	Data Visualization

Install dependencies:

pip install numpy pandas matplotlib scikit-learn

📁 4. Project Structure
AIML-TASK6/
│
├── task6_knn.py        # Main Python script
├── README.md           # Documentation
└── plots/              # Optional folder for images

📊 5. Dataset Description

The project uses the Iris Dataset, which contains:

150 Samples

4 Features

Sepal Length

Sepal Width

Petal Length

Petal Width

3 Classes:

Iris Setosa

Iris Versicolor

Iris Virginica

Dataset is loaded directly from Scikit-learn:

from sklearn.datasets import load_iris

🧪 6. Methodology
Step 1 — Load the Dataset

The dataset is imported using load_iris().

Step 2 — Exploratory Data Check

Converted into a DataFrame for readability.

Step 3 — Split into Train & Test Sets

Used 70% training and 30% testing.

Step 4 — Feature Normalization

Used StandardScaler() because KNN is distance-based.

Step 5 — Train Multiple KNN Models

Models are trained for K ranging from 1 to 20.

Step 6 — Select the Best K

The K that gives the highest accuracy is chosen.

Step 7 — Evaluate the Final Model

Metrics used:

Accuracy

Confusion Matrix

Classification Report

Step 8 — Visualization

Accuracy vs K plot

Decision boundary plot (using two scaled features)

▶️ 7. How to Run the Project

Open Command Prompt / PowerShell

Navigate to project folder:

cd AIML-TASK6


Run the script:

python task6_knn.py


You will see:

Accuracy results

Confusion matrix

Classification report

Plots opening in new windows

📈 8. Output & Results
Model Outputs Include:

Best K value

Test accuracy

Confusion matrix

Classification report

Graphs Generated:

Accuracy vs K Plot

Decision Boundary Plot

These visualizations help understand how the classifier separates the classes.
