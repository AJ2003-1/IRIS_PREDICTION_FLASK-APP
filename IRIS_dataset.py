import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import pickle as pkl

df = pd.read_csv(r"C:\Users\aaron\OneDrive\Desktop\DATASETS\IRIS.csv")

le = LabelEncoder()
df['species'] = le.fit_transform(df['species'])

# Features and target
X = df.drop('species', axis=1)
y = df['species']

# Split into train and test sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Decision Tree
decision_model= DecisionTreeClassifier()
decision_model.fit(X_train, y_train)

# Predict and evaluate
y_pred = decision_model.predict(X_test)


with open('AJ_data.pkl', 'wb') as file:
    # Pickle the data and dump it to the file
    pkl.dump(decision_model, file)





# # Example prediction
# example = [[5.1, 3.5, 1.4, 0.2]]
# prediction = model.predict(example)
# print("Predicted class for example input:", prediction)

