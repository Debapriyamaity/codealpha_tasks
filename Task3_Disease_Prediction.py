import os
print(os.getcwd())
import pandas as pd
#load the dataset
data=pd.read_csv("Dataset/disease_dataset.csv")
#display the dataset
print(data)
#display dataset information
print("\nDataset Information:")
print(data.info())
#display first 5 rows
print("\nFirst 5 rows:")
print(data.head())
from sklearn.model_selection import train_test_split
#separate input feature and target
X=data.drop("disease",axis=1)
y=data["disease"]
#split dataset into training and testing
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
print("Training Data:",X_train.shape)
print("Testing Data:",X_test.shape)
from sklearn.ensemble import RandomForestClassifier
#create the model
model=RandomForestClassifier(n_estimators=100,random_state=42)
#train the model
model.fit(X_train,y_train)
print("Model Training Completed!")
from sklearn.metrics import accuracy_score,classification_report
#predict using testing data
y_pred=model.predict(X_test)
#calculate  accuracy
accuracy=accuracy_score(y_test,y_pred)
print("model Accuracy:",accuracy*100,"%")
#display classification report
print("\nClassification Report:")
print(classification_report(y_test,y_pred,zero_division=0))
#user inpiut Section
print("\nEnter Your Symptoms:")

symptoms = []

for symptom in ["fever", "cough", "sneezing", "headache", "fatigue", "stomach_pain"]:

    answer = input(f"Do you have {symptom}? (Yes/No): ").strip().lower()

    if answer == "yes":
        symptoms.append(1)
    elif answer == "no":
        symptoms.append(0)
    else:
        print("Invalid input!")
        symptoms.append(0)

print("Symptoms List:", symptoms)

new_data = pd.DataFrame(
    [symptoms],
    columns=["fever", "cough", "sneezing", "headache", "fatigue", "stomach_pain"]
)

prediction = model.predict(new_data)

print("\nDemo Predicted Category:", prediction[0])

