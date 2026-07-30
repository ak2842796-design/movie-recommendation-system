#import library
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
#data set load
iris=load_iris()
x=iris.data[:,:2]#sirf do feature load hoga
print(x)
#model bana aur fit
kmeans=KMeans(n_clusters=3,random_state=42)
kmeans.fit(x)
#prediction
y_means=kmeans.predict(x)
center=kmeans.cluster_centers_#ye hume center dega
#result
plt.scatter(x[:,0],x[:,1],c=y_means,cmap='viridis')#datapoint
plt.scatter(center[:,0],center[:,1],c='red',s=200,marker='x')
plt.xlabel("sepal")
plt.ylabel('simpl width')
plt.title("simple kmeans clustering")
plt.show()