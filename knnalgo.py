#import all libraries
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score,confusion_matrix
#load data
iris=load_iris()
x=iris.data
y=iris.target
print(x,y)
#train test split
x_tarin,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
#scaling data
scaler=StandardScaler()
x_tarin=scaler.fit_transform(x_tarin)
x_test=scaler.transform(x_test)
#model trainning
knn=KNeighborsClassifier(n_neighbors=3)
knn.fit(x_tarin,y_train)
print("model tarin successfully")
#prediction
y_pred=knn.predict(x_test)
print(y_pred)
print(y_test)
#accuracy
accuracy=accuracy_score(y_test,y_pred)
print(f"accuracy:{accuracy*100:.2f}%")

print("Mean of predictions:", y_pred.mean())