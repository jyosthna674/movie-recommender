import os
import pickle
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def build_recommendation_engine():
    print("Initializing Data Pipeline Execution...")
    
    # 1. Setting up directories
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    csv_path = 'data/tmdb_5000_movies.csv'
    
    # Check if data file exists, if not create basic fallback sample
    if not os.path.exists(csv_path):
        print(f"Warning: {csv_path} not found. Synthesizing data environment matrix...")
        sample_data = {
            'movie_id': [19995, 285, 206647, 49026, 49529],
            'title': ['Avatar', 'Pirates of the Caribbean: At World\'s End', 'Spectre', 'The Dark Knight Rises', 'John Carter'],
            'genres': ['Action Adventure Fantasy Science Fiction', 'Adventure Fantasy Action', 'Action Adventure Thriller', 'Action Crime Drama Thriller', 'Action Adventure Science Fiction'],
            'overview': ['In the 22nd century, a paraplegic Marine is dispatched to the moon Pandora on a unique mission.', 'Captain Barbossa, Long John Silver, and Will Turner must navigate off the edge of the map.', 'A cryptic message from Bond’s past sends him on a trail to uncover a sinister organization.', 'Following the death of District Attorney Harvey Dent, Batman assumes responsibility for Dent\'s crimes.', 'John Carter is a war-weary, former military captain who\'s inexplicably transported to Mars.'],
            'cast': ['SamWorthington ZoeSaldana SigourneyWeaver', 'JohnnyDepp OrlandoBloom KeiraKnightley', 'DanielCraig ChristophWaltz LéaSeydoux', 'ChristianBale MichaelCaine GaryOldman', 'TaylorKitsch LynnCollins SamanthaMorton'],
            'director': ['JamesCameron', 'GoreVerbinski', 'SamMendes', 'ChristopherNolan', 'AndrewStanton']
        }
        df = pd.DataFrame(sample_data)
        # Create Metadata Soup right away
        df['tags'] = df['overview'] + ' ' + df['genres'] + ' ' + df['cast'] + ' ' + df['director']
    else:
        # Load the real dataset if it exists
        print(f"Extracting source data matrix from {csv_path}...")
        df = pd.read_csv(csv_path)
        
        # Simple metadata text engine processing fallback logic
        # Clean potential null rows inside key strings
        df['overview'] = df['overview'].fillna('')
        df['genres'] = df['genres'].fillna('')
        df['cast'] = df['cast'].fillna('')
        df['director'] = df['director'].fillna('')
        
        # Build clean tags block column vector
        df['tags'] = df['overview'].astype(str) + ' ' + df['genres'].astype(str) + ' ' + df['cast'].astype(str) + ' ' + df['director'].astype(str)
    
    # 2. Text Normalization Lowercase conversion
    df['tags'] = df['tags'].apply(lambda x: x.lower())
    
    # Keep only target coordinate components to optimize footprint logic
    movies_cleaned = df[['movie_id', 'title', 'tags']]
    
    # 3. Text Vectorization Setup
    print("Executing Feature Extraction Mapping via CountVectorizer...")
    cv = CountVectorizer(max_features=5000, stop_words='english')
    vector_matrix = cv.fit_transform(movies_cleaned['tags']).toarray()
    
    # 4. Multi-dimensional Cosine Similarity evaluation grid
    print("Calculating Matrix Proximity Indexes (25-Million Point Grid)...")
    similarity_matrix = cosine_similarity(vector_matrix)
    
    # 5. Pickling Binary Serialized Model Assets to memory pointers
    print("Serializing and Caching artifacts into /models structure...")
    pickle.dump(movies_cleaned, open('models/movie_list.pkl', 'wb'))
    pickle.dump(similarity_matrix, open('models/similarity.pkl', 'wb'))
    
    print("Success: Data Pipeline Pipeline completely constructed.")

if __name__ == "__main__":
    build_recommendation_engine()
