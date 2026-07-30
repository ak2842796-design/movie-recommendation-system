#decision tree algo
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
#loading data
iris=load_iris()
x=iris.data
y=iris.target
print(iris,x,y)
#training test
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
#standard scaler
scaler=StandardScaler()
x_train=scaler.fit_transform(x_train)
x_test=scaler.transform(x_test)
print(x_test)
#model training
clf=DecisionTreeClassifier(criterion='gini',max_depth=3,random_state=42)
clf.fit(x_train,y_train)
print(clf)
#prediction
y_pred=clf.predict(x_test)
print(y_pred,y_test)
#accuracy
print(f"accuracy score:{accuracy_score(y_test,y_pred)*100:.2f}%")
print("\n confusion metrics:\n",confusion_matrix(y_pred,y_test))
print("\n detailed report:\n",classification_report(y_test,y_pred))
# desicion tree visulisation
plt.figure(figsize=(15,10))
plot_tree(clf,
          feature_names=iris.feature_names,
          class_names=iris.target_names,
          filled=True,
          rounded=True,
          fontsize=12)
plt.title("decision tree visulisation(iris dataset)")
plt.show()


