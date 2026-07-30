#import library
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
#datasets load
data=load_breast_cancer()
x=pd.DataFrame(data.data,columns=data.feature_names)
y=data.target
print(x,y)
#train test split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
#random forest classifire
rf_model=RandomForestClassifier(n_estimators=100,max_depth=5,random_state=42)
#model training
rf_model.fit(x_train,y_train)
#predection
y_pred=rf_model.predict(x_test)
print(y_pred,y_test)
#accuracy
print(f"model accuracy :{accuracy_score(y_test,y_pred)*100:.2f}%")
print("\n classification report :\n",classification_report(y_test,y_pred))
#visualizition
importance=rf_model.feature_importances_
feature_imp=pd.Series(importance,index=data.feature_names).sort_values(ascending=False)
plt.figure(figsize=(10,6))
sns.barplot(x=feature_imp[:10],y=feature_imp.index[:10])
plt.title("top 10 importance")
plt.xlabel("importance")
plt.ylabel("features")
plt.show()