import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_moons
#model bana
x,_=make_moons(n_samples=250,noise=0.05)
dbscan=DBSCAN(eps=0.2,min_samples=5)
#predict
y_pred=dbscan.fit_predict(x)
#vislization
plt.figure(figsize=(8,5))
plt.scatter(x[:,0],x[:,1],c=y_pred,cmap='plasma',s=40)
plt.title("dbscan clutrering")
plt.xlabel("feature 1")
plt.ylabel("feature 2")
plt.show()