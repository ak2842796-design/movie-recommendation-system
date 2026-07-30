#import library
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
from sklearn.tree import DecisionTreeClassifier

#load datasets
data=load_breast_cancer()
x=pd.DataFrame(data.data,columns=data.feature_names)
y=data.target
print(x,y)

#train test split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

#model training
base_estimator=DecisionTreeClassifier(max_depth=1)
#ready model
ada_model=AdaBoostClassifier(estimator=base_estimator,n_estimators=100,learning_rate=1.0,
                             random_state=42)
ada_model.fit(x_train,y_train)

#predection
y_pred=ada_model.predict(x_test)
print(y_pred,y_test)

#accuracy
print(f"adaboost accuracy score{accuracy_score(y_test,y_pred)*100:.2f}%")
print("\n confusion matrices:\n ",confusion_matrix(y_test,y_pred))
print("\n classifiction reports:\n",classification_report(y_test,y_pred))
