import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,classification_report
#creating a sample dataset

data={
    'income':[25000,40000,50000,20000,60000,35000,70000,15000,80000,30000],'debt':[10000,15000,10000,12000,20000,8000,15000,14000,10000,18000],'payment_history':[1,1,1,0,1,1,1,0,1,0],'credit_score':[1,1,1,0,1,1,1,0,1,0]
}
df=pd.DataFrame(data)
print(df)
#separate input features and traget
x=df[['income','debt','payment_history']]
y=df['credit_score']
print("input Features:")
print(x)
print("target output:")
print(y)
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
print("x training data:")
print(x_train)
print("x testing data:")
print(x_test)
print("y training data:")
print(y_train)
print("y testing data:")
print(y_test)
#creating the Machine Learning Model
model=LogisticRegression() 
#Training the model
model.fit(x_train,y_train)
#make prediction
y_pred=model.predict(x_test)
print("predicted values:")
print(y_pred)
#model accuracy
accuracy=accuracy_score(y_test,y_pred)
print("model accuracy",accuracy)
#classification report
print("classification Report:")
print(classification_report(y_test,y_pred,zero_division=0))
#user input for prediction
print("\nEnter user Details:")
income=float(input("enter income:"))
debt=float(input("enter debt:"))
payment_history=int(input("enter payment_history(1 for Good,0 for Poor):"))
new_data=pd.DataFrame({'income':[income],'debt':[debt],'payment_history':[payment_history]})
prediction=model.predict(new_data)
print("\nPrediction Result:")
if prediction[0]==1:
    print("good credit profile")
else:
    print("poor credit profile")    