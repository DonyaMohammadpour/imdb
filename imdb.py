import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv("imdb_top_1000.csv")

cols = ['Series_Title', 'Director', 'Genre', 'Star1', 'Star2', 'Star3']
df_movies = df[cols].copy()

df_movies['Director'] = df_movies['Director'].str.replace(' ', '_')

df_movies['combined'] = (
    df_movies['Director'] + ' ' +
    df_movies['Genre'] + ' ' +
    df_movies['Star1'] + ' ' +
    df_movies['Star2'] + ' ' +
    df_movies['Star3']
)

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df_movies['combined'])

similarity_matrix = cosine_similarity(X)


def recommend_movies(movie_title, top_n=5):

    try:
        idx = df_movies[df_movies['Series_Title'] == movie_title].index[0]
    except IndexError:
        print(f"فیلم '{movie_title}' در لیست یافت نشد.")
        return


    sim_scores = list(enumerate(similarity_matrix[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_n+1]

    print(f"\n{top_n} فیلم مشابه با '{movie_title}':")
    for i, (j, score) in enumerate(sim_scores, start=1):
        print(f"{i}. {df_movies.iloc[j]['Series_Title']} (شباهت: {score:.3f})")

movie_input = input("نام فیلم مورد نظر را وارد کنید: ")
recommend_movies(movie_input)