import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
df = pd.read_csv("spotify_millsongdata.csv")  # adjust file path

# Create TF-IDF matrix
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['text'].fillna(''))
tfidf_matrix = tfidf_matrix.astype('float32')

def recommend_songs_by_name(song, top_n=5):
    song_name_clean = song.strip().lower()
    
    # Normalize the dataset column
    df['song_name_clean'] = df['song'].str.strip().str.lower()
    
    # Find the song in the dataset
    matched_songs = df[df['song_name_clean'] == song_name_clean]
    
    if matched_songs.empty:
        print(f"⚠️ Song '{song}' not found in dataset.")
        print("Here are some songs from your dataset instead:")
        print(df['song_name'].head(top_n))
        return None
    
    # Your recommendation logic (example: get top_n similar songs)
    # This is just a placeholder; replace with your actual recommendation code
    recommended = df[df['song_name_clean'] != song_name_clean].head(top_n)
    
    return recommended['song'].tolist()