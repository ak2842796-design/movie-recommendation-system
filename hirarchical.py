import matplotlib.pyplot as plt
import scipy.cluster.hierarchy as sch
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import make_blobs
#dummy banana 50 points 3 group
x,_=make_blobs(n_samples=50,centers=3,cluster_std=0.6,random_state=42)
plt.figure(figsize=(10,5))
dendrogram=sch.dendrogram(sch.linkage(x,method='ward'))
plt.title('dendrogram (tree diagram)')
plt.xlabel("datapoin")
plt.ylabel("euclidean distance")
plt.show()
#model train
model=AgglomerativeClustering(n_clusters=3,linkage='ward')
y_predict=model.fit_predict(x)
plt.scatter(x[:,0],x[:,1],c=y_predict,cmap='rainbow')
plt.title('hierarchical clustrein results')
plt.show()