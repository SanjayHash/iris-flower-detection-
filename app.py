# goal : classify the flower based on its predictions
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt  #imported neccessary libraries
import seaborn as sns
from sklearn.model_selection import train_test_split 
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score,classification_report

# loading the dataset 
from sklearn.datasets import load_iris
iris = load_iris()
df=pd.DataFrame(iris.data,columns=iris.feature_names)

#EDA  : Exploratory Data Analysis
print(df.describe())
print(df.isnull().sum())
df.hist()
# plt.show()

# Preprocessing the data , here : iris//
X =df
y = iris.target
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2) 
# Note:
#      X_train,y_train is the training data.
#      X_test,y_test is the target data .That is the answer 
#      So basically , we are giving here ||0.2|| test_size 
#      80% of the features and the target are used for training the model
#      for the model to test :  X_test is used
#      the y_test is used to compare the model's accuracy..


# Training the model 
model = DecisionTreeClassifier()
model.fit(X_train,y_train)
print(" training completed")

# Evaluating the model 
y_pred = model.predict(X_test)
print(accuracy_score(y_test,y_pred))
print(classification_report(y_test,y_pred))
