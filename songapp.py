import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import requests
import base64

# Spotify API credentials (replace with your actual credentials)
CLIENT_ID = "5bad5e514ede457e8574a37f7e376f3b"
CLIENT_SECRET = "16d6344e0bee4771be2e2a72be555e88"

def get_spotify_token(client_id, client_secret):
    """Get access token from Spotify API"""
    auth_string = f"{client_id}:{client_secret}"
    auth_bytes = auth_string.encode('utf-8')
    auth_base64 = base64.b64encode(auth_bytes).decode('utf-8')
    
    url = 'https://accounts.spotify.com/api/token'
    headers = {
        'Authorization': f'Basic {auth_base64}',
        'Content-Type': 'application/x-www-form-urlencoded'
    }
    data = {'grant_type': 'client_credentials'}
    
    response = requests.post(url, headers=headers, data=data)
    response.raise_for_status()
    return response.json()['access_token']

def get_album_cover_by_search(track_name, artists, access_token):
    """Get album cover image URL by searching track name and artists"""
    # Clean the track name and artists for search
    clean_track_name = track_name.split(' - ')[0].split(' (')[0]
    primary_artist = artists.split(',')[0].split(';')[0].strip()
    
    # Search for the track
    query = f"track:{clean_track_name} artist:{primary_artist}"
    url = 'https://api.spotify.com/v1/search'
    headers = {'Authorization': f'Bearer {access_token}'}
    params = {
        'q': query,
        'type': 'track',
        'limit': 1
    }
    
    response = requests.get(url, headers=headers, params=params)
    response.raise_for_status()
    search_data = response.json()
    
  # Get cover URL from search results
    if search_data['tracks']['items']:
        track = search_data['tracks']['items'][0]
        images = track['album']['images']
        cover_url = images[0]['url'] if images else None
        return cover_url
    
    return None

# Page configuration
st.set_page_config(
    page_title="Music Recommendation System",
    page_icon="",
    layout="wide"
)

# Load and prepare data
@st.cache_data
def load_data():
    df = pd.read_csv("spotify_tracks_data.csv")
    df = df[['track_name', 'artists', 'track_genre']].copy()
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True) #  after the null value removal index value will be changed so we need to reset it
    return df

@st.cache_data
def prepare_model(df):
    df['combined_features'] = (df['track_name'].astype(str) + ' ' +
                               df['artists'].astype(str) + ' ' +
                               df['track_genre'].astype(str)).str.lower()
    
    tfidf = TfidfVectorizer(stop_words='english', max_features=3000)
    tfidf_matrix = tfidf.fit_transform(df['combined_features'])
    cos_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return cos_sim

def recommend_basic(df, cos_sim, track_name, top_n=3, show_scores=True):
    matches = df.index[df['track_name'].str.lower() == track_name.lower()].tolist()
    if not matches:
        matches = df.index[df['track_name'].str.lower().str.contains(track_name.lower())].tolist()
    if not matches:
        return None
    idx = matches[0]
    sims = list(enumerate(cos_sim[idx]))
    sims = [ (i, score) for i, score in sims if i != idx ]
    sims = sorted(sims, key=lambda x: x[1], reverse=True)[:top_n]
    results = [{
        'track_name': df.iloc[i]['track_name'],
        'artists': df.iloc[i]['artists'],
        'track_genre': df.iloc[i]['track_genre'],
        'similarity': float(np.round(score, 4))
    } for i, score in sims]
    res_df = pd.DataFrame(results)
    if not show_scores:
        res_df = res_df.drop(columns=['similarity'])
    return res_df

# Main app
def main():
    st.title(" Music Recommendation System")
    st.markdown("Discover similar tracks based on your favorite songs!")
    
    # Load data
    try:
        df = load_data()
        cos_sim = prepare_model(df)
    except FileNotFoundError:
        st.error("Error: 'spotify_tracks_data.csv' file not found. Please make sure the file is in the same directory.")
        return
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return
    
    # Sidebar
    st.sidebar.header("Settings")
    top_n = st.sidebar.slider("Number of recommendations", 1, 10, 5)
    show_scores = st.sidebar.checkbox("Show similarity scores", value=True)
    
    # Get Spotify token
    try:
        access_token = get_spotify_token(CLIENT_ID, CLIENT_SECRET)
        cover_available = True
    except Exception as e:
        st.sidebar.warning(f"Spotify API unavailable: {e}")
        access_token = None
        cover_available = False
    
    # Track selection
    st.subheader("Find Similar Music")
    
    # Auto-suggest track names
    track_list = df['track_name'].unique().tolist()
    selected_track = st.selectbox(
        "Select a track:",
        options=[''] + track_list,
        format_func=lambda x: 'Choose a track...' if x == '' else x
    )
    
    if selected_track:
        if st.button("Get Recommendations", type="primary"):
            with st.spinner("Finding similar tracks..."):
                recommendations = recommend_basic(df, cos_sim, selected_track, top_n, show_scores)
                
            if recommendations is not None and not recommendations.empty:
                st.success(f"Found {len(recommendations)} recommendations similar to '{selected_track}'")
                
                # Display recommendations 
                for idx, row in recommendations.iterrows():
                    with st.container():
                        col1, col2, col3 = st.columns([1, 3, 1])
                        
                        # Album cover in first column (larger size)
                        with col1:
                            cover_url = None
                            if cover_available and access_token:
                                try:
                                    cover_url = get_album_cover_by_search(
                                        row['track_name'], 
                                        row['artists'], 
                                        access_token
                                    )
                                except Exception as e:
                                    cover_url = None
                            
                            if cover_url:
                                st.image(cover_url, width=150)  # Increased from 80 to 150
                            else:
                                # Show a larger music icon as fallback
                                st.markdown("<div style='text-align: center; font-size: 80px;'>🎵</div>", unsafe_allow_html=True)
                        
                        # Track info in second column
                        with col2:
                            st.markdown(f"### {row['track_name']}")
                            st.page_link(label=f" Watch on YouTube", page="https://www.youtube.com/results?search_query="+row['track_name'].replace(" ","+"))
                            st.markdown(f"**Artists:** {row['artists']}")
                            st.markdown(f"**Genre:** {row['track_genre']}")
                        
 # Similarity score in third column
                        with col3:
                            if show_scores and 'similarity' in row:
                                similarity_percent = row['similarity'] * 100
                                st.markdown("###")
                                st.markdown("###")
                                st.metric(
                                    "Similarity", 
                                    f"{similarity_percent:.1f}%",
                                    delta=None
                                )
                        
                        st.divider()
            else:
                st.error("Track not found. Please try another name.")
    
    # Statistics
    st.sidebar.header("Dataset Info")
    st.sidebar.write(f"Total tracks: {len(df)}")
    st.sidebar.write(f"Unique artists: {df['artists'].nunique()}")
    st.sidebar.write(f"Unique genres: {df['track_genre'].nunique()}")

if __name__ == "__main__":
    main()
