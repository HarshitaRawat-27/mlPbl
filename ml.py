"""
Module 3 Project(Machine Learning Models)
Project Topic > Cyber Threat Analysis on Android Apps

Step 1: First install all the libraries which are required like androguard
Step 2: import all the libraries
      pandas, numpy , matplotlib seaborn, os, and glob for file reading, androguard

"""

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import glob
# imported for processing apk files
from androguard.core.apk import APK
from androguard.misc import AnalyzeAPK
import csv
# import libreries for machine learninng model
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

"""
Connect to drive fo accessing APk files
"""

# # %%
# from google.colab import drive
# drive.mount("/content/drive")

"""
Step 3 : Download the file and collect in saperate folder
Suspisious APK -> Download from malware market
benign APK -> Download from APKMirror, APKpure
Step 4: create the erray of all file from both folder
Step 4: Extracted feature from the file using androguard analyzeAPK as writen in project information
  A. permission
  B. Activities
  C. Intends
  D. Api calls
"""

# %%
# Path of the APK sourse files
suspicious_files =glob.glob("/content/drive/MyDrive/apk_files/suspicious/*.apk")
benign_files =glob.glob("/content/drive/MyDrive/apk_files/benign/*.apk")

# Function to extract feature from APK files
def extract_file_detail(apk_file_path, label):
  try:
        apk, dvm, analysis = AnalyzeAPK(apk_file_path)
        permissions = apk.get_permissions()[:10]
        activities = apk.get_activities()[:5]
        # Get the intents from every activities aand save in list
        intents = []
        for activity in activities:
          intents.extend(apk.get_intent_filters("activity",activity))

        # Get the Api calls
        api_call =set()
        for method in analysis.get_methods():
            if method.is_external():
                    api_call.add(method.name)
        file_detail = { "app_name": os.path.basename(apk_file_path),
                "permission": permissions,
                "activities": activities,
                "intents": intents,
                "api_calls": list(api_call),
                "class":label
                  }
        return file_detail
          # handle error if file in encrypted or any other issue occur while processing the file
          # because getting too much error for processing files
  except RuntimeError as e:
      if "encrypted" in str(e).lower():
            print(f"Skipping encrypted APK: {apk_file_path}")
      else:
            print(f"Error analyzing {apk_file_path}: {e}")
      return None
  except Exception as e:
        print(f"General error with {apk_file_path}: {e}")
        return None

# Collect all APKs file from the both folders
apk_files = []
for file_list, label in [(suspicious_files, "malicious"),(benign_files, "benign")]:
    for path in file_list:
        if os.path.exists(path):
            apk_files.append((path, label))
        else:
            print("file not exits")

# Extract data of APK files
extracted_data = []
for apk_path, label in apk_files:
    features = extract_file_detail(apk_path, label)
    if features:
        extracted_data.append(features)

"""
Step 5: Save files feature in CSV files
Step 6: Extract the permision of all file and if permission is present, mark as 1 else mark as 0

"""

# %%
# Get the permission which is going to used
permissions = set()
for data in extracted_data:
    permissions.update(data["permission"])
permissions = sorted(permissions)
# print(permissions)

# Destination path of csv file
output_csv ='output.csv'

with open(output_csv, mode="w", newline="", encoding="utf-8") as csvfile:
    # Creating head column of csv files
    fieldnames = ["apk_name"] + permissions + ["activities", "intents", "api_calls", "class"]
    writer = csv.DictWriter(csvfile,fieldnames=fieldnames)
    writer.writeheader()
    # Adding the data into csv files
    for data in extracted_data:
        row = {"apk_name": data["app_name"],
            "activities": len(data["activities"]),
            "intents": len(data["intents"]),
            "api_calls": len(data["api_calls"]),
            "class": data["class"]
               }
          # Checking the permission if its present mark 1 else 0
        for permission in permissions:
            row[permission] = 1 if permission in data["permission"] else 0

"""
Now data processing part is done so moving to next step Step 8: Design SVM and KNN model
1. SVM : divide the  entire dataset in a ratio of 1:3 (75% of data is for training and 25% for testing).
2. rbf kernel as input/output is binary
3. Analyze accuracy using confusion matrix.
"""

# %%
dataset =pd.read_csv("dataset.csv")
df = dataset.copy()
# print(df.info())

# We dont need app_name so will remove it
df=df.drop("apk_name",axis=1)

df["class"] =df["class"].map({"benign":1,"malicious":0})
target = df["class"]
test = df.drop("class",axis=1)

# step 1 Spliting the data
x_train, x_test, y_train, y_test = train_test_split(test, target, test_size=0.25, random_state=42)

# step 2 :create a svm model
svm_model = SVC(kernel="rbf")
svm_model.fit(x_train, y_train)

#step 3: predict the model
y_pred = svm_model.predict(x_test)

# step 4 Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
class_report = classification_report(y_test, y_pred,output_dict=True)


# Data visualization of decision Tree model
# convert report into data frame for data visualization
report =pd.DataFrame(class_report).T

# Plot the classification report
report.plot(kind="bar", figsize=(10, 5), colormap="viridis")
plt.title("Classification Report Visualization of SVM model")
plt.xlabel("Classes / Metrics")
plt.ylabel("Scores")
plt.legend(loc="lower right")
plt.show()

# confusion metrix
plt.figure(figsize=(6, 5))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="inferno", cbar=False,
            xticklabels=np.unique(y_test), yticklabels=np.unique(y_test))
plt.xlabel("Predicted Labels")
plt.ylabel("True Labels")
plt.title("Confusion Matrix for SVM Model")
plt.show()

"""
Next step to design KNN model along with a Decision tree.
And then do visualization of of classification report and confusion metrix
"""

# %%
# Knn Model
# Step 1: create Knn model as we already have split data
knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(x_train, y_train)
knn_pred = knn_model.predict(x_test)

# step 2:
Decision_tree_model = DecisionTreeClassifier()
Decision_tree_model.fit(x_train, y_train)

# step 3 : predict decision tree model
Dtm_pred = Decision_tree_model.predict(x_test)

# step 4: evaluate the model
accuracy = accuracy_score(y_test, knn_pred)
conf_matrix = confusion_matrix(y_test, knn_pred)
class_report = classification_report(y_test, knn_pred,output_dict=True)


# Data visualization of decision Tree model
# convert report into data frame for data visualization
report =pd.DataFrame(class_report).T

# Plot the classification report
report.plot(kind="bar", figsize=(10, 5), colormap="viridis")
plt.title("Classification Report Visualization")
plt.xlabel("Classes / Metrics")
plt.ylabel("Scores")
plt.legend(loc="lower right")
plt.show()
# confusion metrix
plt.figure(figsize=(6, 5))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="magma", cbar=False,
            xticklabels=np.unique(y_test), yticklabels=np.unique(y_test))
plt.xlabel("Predicted Labels")
plt.ylabel("True Labels")
plt.title("Confusion Matrix for KNN Model")
plt.show()
