from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
#2data set load
iris=datasets.load_iris()
print(iris)
x=iris.data
y=iris.target
print(x,y)
df=pd.DataFrame(x,columns=iris.feature_names)
df['species']=y
print("fist 5 rows of the dataset")
print(df.head())
#model train test split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
model=GaussianNB()
model.fit(x_train,y_train)
#prediction
y_pred=model.predict(x_test)
print(y_train,y_test)
#accuracy
accuracy=accuracy_score(y_test,y_pred)
print(f"\n model accuracy report:{accuracy*100:.2f}%")
print(f"\n classification report")
print(classification_report(y_test,y_pred,target_names=iris.target_names))
cm=confusion_matrix(y_test,y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=iris.target_names,yticklabels=iris.target_names)
plt.xlabel('predicted')
plt.ylabel('actual')
plt.title("confusion matricx-naive bayes")
plt.show()