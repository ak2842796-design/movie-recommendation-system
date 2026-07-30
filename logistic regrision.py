#logistice regrision
#importing the library
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
#ls=yeh hamare main algo hai jo classification karega(maligant ya benign)
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
data=load_breast_cancer()
print(data)
x=pd.DataFrame(data.data,columns=data.feature_names)
print(x)
y=data.target
print(y)

#training and testing data
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

#feature scaling
scaler=StandardScaler()
x_train=scaler.fit_transform(x_train)
x_test=scaler.transform(x_test)

#model tarining
model=LogisticRegression()
model.fit(x_train,y_train)
print("model train successfull")

# model training
model=LogisticRegression()
model.fit(x_train,y_train)

#prediction
y_pred=model.predict(x_test)
print(y_pred)
print(y_test)

#accuracy test
print(f"accuracy score:{accuracy_score(y_test,y_pred):.4f}")
print(classification_report(y_test,y_pred))

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix,ConfusionMatrixDisplay
cm=confusion_matrix(y_test,y_pred)
disp=ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=data.target_names)
disp.plot(cmap=plt.cm.Blues)
plt.title("confusion matric:model performance")
plt.show()