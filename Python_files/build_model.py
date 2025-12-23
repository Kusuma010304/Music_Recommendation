from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
import pandas as pd
import joblib

df = pd.read_csv("spotify_millsongdata.csv")
df = df[['artist', 'song', 'text']].dropna().head(10000)  # use smaller subset

vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(df['text'])

# Use NearestNeighbors instead of full cosine_sim matrix
nn = NearestNeighbors(metric='cosine', algorithm='brute')
nn.fit(tfidf_matrix)

joblib.dump(df, "df_cleaned.pkl")
joblib.dump((vectorizer, nn), "nn_model.pkl")  # save vectorizer + model

print("✅ Model built with NearestNeighbors")
