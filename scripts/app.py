import streamlit as st
import pickle
import pandas as pd

st.set_page_config(page_title="AI Recommendation System", layout="centered")
st.title('🎬 Movie Recommendation Engine')
st.write("AI-powered vector search framework to identify film match proximities instantly.")

# Defensive try/except operational pipeline check
try:
    # Read Binary local stream model caches
    movies = pickle.load(open('models/movie_list.pkl', 'rb'))
    similarity = pickle.load(open('models/similarity.pkl', 'rb'))
    
    movie_titles = movies['title'].values
    
    # Setup frontend search selection array target
    selected_movie = st.selectbox(
        "Search or choose a base film metadata framework:",
        movie_titles
    )
    
    if st.button('Compute Proximity Recommendations'):
        st.write("---")
        # 1. Find index matching targeted query sequence title array element
        movie_idx = movies[movies['title'] == selected_movie].index[0]
        
        # 2. Fetch specific row coordinates vector indices mapping array lists
        similarity_distances = similarity[movie_idx]
        
        # 3. Tuple tracking sorting configuration list array mappings
        # Enumerates, sorts via reverse index, clips top 5 pairs, skips self index reference position 0
        recommended_tuples = sorted(
            list(enumerate(similarity_distances)), 
            reverse=True, 
            key=lambda x: x[1]
        )[1:6]
        
        st.subheader(f"Top Matched Recommendations for '{selected_movie}':")
        
        # Display extracted outputs dynamically inside visual layouts
        for rank, item in enumerate(recommended_tuples, 1):
            target_title = movies.iloc[item[0]].title
            match_score = item[1] * 100
            st.info(f"**{rank}. {target_title}** — Matrix Match Score: {match_score:.2f}%")

except FileNotFoundError:
    st.error("⚠️ Pipeline Error: Binary Model Artifact System Mismatch.")
    st.warning("The recommendation ledger assets (`movie_list.pkl` & `similarity.pkl`) are missing inside the `models/` directory hierarchy structure.")
    st.info("💡 Next Fix Action Step: Open your project system console terminal window workspace and command: **`python recommend.py`** to instantly parse your datasets configurations.")
