import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
#%matplotlib inline
import seaborn as sns
from sklearn.datasets import fetch_openml
boston=fetch_openml(name='boston',version=1,as_frame=True,parser='pandas')
print(boston)
df=boston.frame
print(df.head())
df['price']=boston.target
print(df.head())
#divding the dataset into dependent and independent features
x = df.iloc[:, :-1]
print(x.head())
y=df.iloc[:,-1]
print(y.head())
#liner regration
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
x=x.astype(float)
y=y.astype(float)
lin_reg=LinearRegression()
mse=cross_val_score(lin_reg,x,y,scoring='neg_mean_squared_error',cv=5)
print(mse)
mean_mse=np.mean(mse)
print("mse scores per fold:",mse)
print("Average Negative mse",mean_mse)
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
lin_reg.fit(x_train,y_train)
print("Model Trained Successfully")

prediction=lin_reg.predict(x_test)
print(prediction)
comparison_df=pd.DataFrame({'Actual':y_test,'Prediction':prediction})
print(comparison_df.head())

from sklearn import metrics
#1.R squared score(best possbile score is 1.0)
r2=metrics.r2_score(y_test,prediction)
#2 mean absolute error(average error in price unit)
mae=metrics.mean_absolute_error(y_test,prediction)
rmse=np.sqrt(metrics.mean_squared_error(y_test,prediction))
print(f"r sqared score:{r2:.4f}")
print(f"mean averange error(MAE):{mae:.4f}")
print(f"root mean square error (rmse):{rmse:.4f}")

#RIdge Regession
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
ridge=Ridge()
param={'alpha':[1e-15,1e-10,1e-8,1e-3,1e-2,1,5,10,20]}
ridge_regressor=GridSearchCV(ridge,param,scoring='neg_mean_squared_error',cv=5)
ridge_regressor.fit(x,y)
print(ridge_regressor.best_params_)
print(ridge_regressor.best_score_)

#lasso resresion
from sklearn.linear_model import Lasso
from sklearn.model_selection import GridSearchCV
lasso=Lasso()
param={'alpha':[1e-15,1e-10,1e-8,1e-2,1,5,10,20]}
lasso_regressor=GridSearchCV(lasso,param,scoring='neg_mean_squared_error',cv=5)
lasso_regressor.fit(x,y)
print(lasso_regressor.best_params_)
print(lasso_regressor.best_score_)

#teasting all data
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
#ensure data is numerical
x=x.astype(float)
y=y.astype(float)
#1scale the feature[essential for ridge and lasso]
scaler=StandardScaler()
x_scaled=scaler.fit_transform(x)
#2split int traing and testing
x_train,x_test,y_train,y_test=train_test_split(x_scaled,y,test_size=0.2,random_state=42)

from sklearn.linear_model import LinearRegression
lin_reg=LinearRegression()
lin_reg.fit(x_train,y_train)
#predict and calculate
lin_pred=lin_reg.predict(x_test)
lin_acc=r2_score(y_test,lin_pred)*100
print(f"linear regresion accuracy:{lin_acc:.2f}%")

#Ridge regresion
from sklearn.linear_model import Ridge
ridge_reg=Ridge(alpha=10.0)
ridge_reg.fit(x_train,y_train)

#predict and calculate accuracy
ridge_pred=ridge_reg.predict(x_test)
ridge_acc=r2_score(y_test,ridge_pred)*100
print(f"ridge regresion accuraacy :{ridge_acc:.2f}%")

#lasso regresion 
from sklearn.linear_model import Lasso
lasso_reg=Lasso(alpha=0.1)
lasso_reg.fit(x_train,y_train)
#predict and calculate accurancy

lasso_pred=lasso_reg.predict(x_test)
lasso_acc=r2_score(y_test,lasso_pred)*100
print(f"lasso accuracy{lasso_acc:.2f}%")