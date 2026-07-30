import numpy as np
import pandas as pd

movies=pd.read_csv('tmdb_5000_movies.csv')
credits=pd.read_csv('tmdb_5000_credits.csv')
print(movies.head())
print(credits.head(1))

#merge datafreame
movies=movies.merge(credits,on='title')
print(movies.head(1))
print(credits.shape)
print(movies['original_language'].value_counts)
print(movies.info())
#genres,id,keywords,overview,revenue,cast,crew
movies=movies[['movie_id','title','overview','genres','keywords','revenue','cast','crew']]
print(movies.head())
print(movies.dropna(inplace=True))
print(movies.isnull().sum())
print(movies.duplicated().sum())
print(movies.iloc[0].genres)#iloc location batab ta hai
#is data ko{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}, {"id": 14, "name": "Fantasy"}, {"id": 878, "name": "Science Fiction"}]
# is may lay kar anan


### data preprocrsing
import ast
ast.literal_eval
def convert(obj):
    l=[]
    for i in ast.literal_eval(obj):
        l.append(i['name'])
    return l
print(movies['genres'].apply(convert))
print(movies.head())
print(movies['keywords'].apply(convert))
print(movies.head())
#3actor kay name nikala gaa
def convert3(obj):
    l=[]
    counter=0
    for i in ast.literal_eval(obj):
        if counter!=3:
            l.append(i['name'])
            counter+=1
        else:
            break
    return l        
movies['cast']=movies['cast'].apply(convert3)
print(movies.head())
#dirictor crew
def fetch_director(obj):
    l=[]
    for i in ast.literal_eval(obj):
        if i['job']=='Director':
            l.append(i['name'])
            break
    return l
movies['crew']=movies['crew'].apply(fetch_director)
print(movies.head())    
#overaiew using lamda function
movies['overview']=movies['overview'].apply(lambda x:x.split())
print(movies.head())
#remove space ku ki testing  kay time machnie name mai confuge na ho
movies['genres']=movies['genres'].apply(lambda x:[i.replace(" ","") for i in x])
movies['cast']=movies['cast'].apply(lambda x:[i.replace(" ","") for i in x])
movies['crew']=movies['crew'].apply(lambda x:[i.replace(" ","") for i in x])
movies['keywords']=movies['keywords'].apply(lambda x:[i.replace(" ","") for i in x])
print(movies.head())
#sabko col ko ek list mai merge kar deta hai may joint kar dega
movies['tages']=movies['cast']+movies['crew']+movies['genres']+movies['keywords']+movies['overview']
print(movies.head())
#jo ha may chai yo ek mai kar legay
new_df=movies[['movie_id','title','tages']]
print(new_df)

#list ko str mai convert kar diya jata hai
new_df['tages']=new_df['tages'].apply(lambda x:" ".join(x))

# similar word samr ho ex love loved=love,dance danced=dance hi hoga 
import nltk
from nltk.stem.porter import PorterStemmer
ps=PorterStemmer()
def stem(text):
    t=[]
    for i in text.split():
        t.append(ps.stem(i))
    return " ".join(t)  
print(new_df['tages'].apply(stem))  

print(new_df['tages'][0])

#lower case mai convert kar detay hai
new_df['tages']=new_df['tages'].apply(lambda x:x.lower())
print(new_df.head())


#vectorization
#mare 5000 movies movie id ,name, hai tags mujay in tags ko vector mai convert kar na  hai jasi hi mai vecrotr mai convert karu ga  har movie ek vector ban jay gaa
# closes vector ko pakarn na hai hum iss may-- bag of words techniqe use kare -- 
#sab tages ko concatinate kar diya large text lay gay
#action  future words=w1 2 4 ,w3 3 4----w5000
# m1 1 3 m2 3 4 5 ,most commman word kita ni bar ara hai
# vector mai is to a ko hato doo
print(new_df['tages'][1])
#vector kay liy hum sklearn use kare ga
from sklearn.feature_extraction.text import CountVectorizer
cv=CountVectorizer(max_features=5000,stop_words='english')
vector=cv.fit_transform(new_df['tages']).toarray()
print(vector)
print(vector.shape)
print(vector[0])
print(cv.get_feature_names_out())
print(ps.stem('loved'))
print(stem('barbossa, long believed to be dead, has come back to life and is headed to the edge of the earth with will turner and elizabeth swann. but nothing is quite as it seems.'))
#har movies ka har movies kay saath distance calculate karna hai  distance jitna jayda hi ga simlarity utana kam hoga
#hami cosine distance nitalana hai har movie kay sath
from sklearn.metrics.pairwise import cosine_similarity
similarty=cosine_similarity(vector)
print(similarty[0])
print(sorted(list(enumerate(similarty[0])),reverse=True,key=lambda x:x[1])[1:6])

def recommend(movie):
    movie_index=new_df[new_df['title']==movie].index[0]
    distance=similarty[movie_index]
    movies_list=sorted(list(enumerate(distance)),reverse=True,key=lambda x:x[1])[1:6]
    for i in movies_list:
        print(new_df.iloc[i[0]].title)
recommend('Batman Begins')
print(new_df.iloc[1216].title)
import pickle
pickle.dump(new_df,open('Movies.pkl','wb'))
print(new_df['title'].values)
pickle.dump(new_df.to_dict(),open('movie_dict.pkl','wb'))
pickle.dump(similarty,open('similarity.pkl','wb'))