# Movie Recommendation System 🎬

A movie recommender that implements **two** classic recommendation
techniques:

1. **Content-Based Filtering** — recommends movies similar to one you liked,
   based on genre/plot text, using TF-IDF vectorization + cosine similarity.
2. **Collaborative Filtering** — recommends movies to a user based on the
   preferences of similar users, using a user-item ratings matrix + cosine
   similarity.

## 📊 Example Output

```
Because you liked 'Inception', you might also like:
  - Guardians of the Galaxy (Action Comedy Sci-Fi) | similarity: 0.138
  - Shutter Island (Thriller Mystery Drama) | similarity: 0.136
  - A Quiet Place (Horror Thriller Sci-Fi) | similarity: 0.131
  - The Matrix (Action Sci-Fi) | similarity: 0.13
  - The Avengers (Action Adventure Sci-Fi) | similarity: 0.127

Recommended for User 1:
  - Guardians of the Galaxy (Action Comedy Sci-Fi) | predicted score: 5.28
  - Mad Max Fury Road (Action Adventure Sci-Fi) | predicted score: 1.869
  - The Dark Knight (Action Crime Drama) | predicted score: 1.869
```

## 🧠 How It Works

**Content-Based:**
- Combines each movie's genres + description into one text field
- Converts text to TF-IDF vectors (down-weighting common words)
- Computes cosine similarity between all movie pairs
- Recommends the most similar movies to the one provided

**Collaborative Filtering:**
- Builds a user-item ratings matrix from `ratings.csv`
- Computes cosine similarity between users based on rating patterns
- Recommends movies liked by similar users that the target user hasn't rated yet

## 🚀 How to Run

```bash
pip install pandas numpy scikit-learn
python movie_recommender.py
```

## 🛠 Tech Stack

- Python
- pandas (data handling)
- scikit-learn (TF-IDF, cosine similarity)

## 📁 Files

- `movie_recommender.py` — main script with both recommender classes
- `movies.csv` — sample dataset of 30 movies (title, genres, description)
- `ratings.csv` — sample dataset of user ratings (10 users)

## 💡 What I Learned

- The difference between content-based and collaborative filtering
- How TF-IDF turns text into numerical vectors for similarity comparison
- How to build and query a user-item ratings matrix
- Cold-start limitations: content-based filtering works even with no
  ratings, while collaborative filtering needs enough user data to find
  meaningful similarities
