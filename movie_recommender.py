"""
Movie Recommendation System
-----------------------------
Implements two recommendation approaches:

1. Content-Based Filtering: recommends movies similar to a given movie,
   based on genres/description, using TF-IDF + cosine similarity.

2. Collaborative Filtering: recommends movies to a user based on ratings
   patterns from similar users (user-based, using cosine similarity on
   the user-item ratings matrix).

Author: <your name>
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# Content-Based Filtering
# ---------------------------------------------------------------------------

class ContentBasedRecommender:
    def __init__(self, movies_path="movies.csv"):
        self.movies = pd.read_csv(movies_path)
        # Combine genres + description into a single text field
        self.movies["combined_features"] = (
            self.movies["genres"] + " " + self.movies["description"]
        )

        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.tfidf_matrix = self.vectorizer.fit_transform(
            self.movies["combined_features"]
        )
        self.similarity_matrix = cosine_similarity(self.tfidf_matrix)

    def recommend(self, title, top_n=5):
        matches = self.movies[self.movies["title"].str.lower() == title.lower()]
        if matches.empty:
            print(f"Movie '{title}' not found in the dataset.")
            return []

        idx = matches.index[0]
        sim_scores = list(enumerate(self.similarity_matrix[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = [s for s in sim_scores if s[0] != idx][:top_n]

        recommendations = []
        for movie_idx, score in sim_scores:
            recommendations.append({
                "title": self.movies.iloc[movie_idx]["title"],
                "genres": self.movies.iloc[movie_idx]["genres"],
                "similarity": round(score, 3),
            })
        return recommendations


# ---------------------------------------------------------------------------
# Collaborative Filtering (user-based)
# ---------------------------------------------------------------------------

class CollaborativeRecommender:
    def __init__(self, ratings_path="ratings.csv", movies_path="movies.csv"):
        self.ratings = pd.read_csv(ratings_path)
        self.movies = pd.read_csv(movies_path)

        self.user_item_matrix = self.ratings.pivot_table(
            index="user_id", columns="movie_id", values="rating"
        ).fillna(0)

        self.user_similarity = cosine_similarity(self.user_item_matrix)
        self.user_similarity_df = pd.DataFrame(
            self.user_similarity,
            index=self.user_item_matrix.index,
            columns=self.user_item_matrix.index,
        )

    def recommend(self, user_id, top_n=5):
        if user_id not in self.user_item_matrix.index:
            print(f"User {user_id} not found in the dataset.")
            return []

        # Find similar users (excluding self)
        similar_users = self.user_similarity_df[user_id].drop(user_id)
        similar_users = similar_users.sort_values(ascending=False)

        # Weighted sum of ratings from similar users
        weighted_ratings = pd.Series(dtype=float)
        for other_user, similarity in similar_users.items():
            if similarity <= 0:
                continue
            other_ratings = self.user_item_matrix.loc[other_user]
            weighted_ratings = weighted_ratings.add(
                other_ratings * similarity, fill_value=0
            )

        # Remove movies the user has already rated
        already_rated = self.user_item_matrix.loc[user_id]
        already_rated_ids = already_rated[already_rated > 0].index
        weighted_ratings = weighted_ratings.drop(
            index=already_rated_ids, errors="ignore"
        )

        top_movie_ids = weighted_ratings.sort_values(ascending=False).head(top_n).index

        recommendations = []
        for movie_id in top_movie_ids:
            movie_row = self.movies[self.movies["movie_id"] == movie_id]
            if not movie_row.empty:
                recommendations.append({
                    "title": movie_row.iloc[0]["title"],
                    "genres": movie_row.iloc[0]["genres"],
                    "predicted_score": round(weighted_ratings[movie_id], 3),
                })
        return recommendations


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("CONTENT-BASED FILTERING")
    print("=" * 60)
    content_recommender = ContentBasedRecommender("movies.csv")

    for movie in ["Inception", "The Notebook", "Toy Story"]:
        print(f"\nBecause you liked '{movie}', you might also like:")
        recs = content_recommender.recommend(movie, top_n=5)
        for r in recs:
            print(f"  - {r['title']} ({r['genres']}) | similarity: {r['similarity']}")

    print("\n" + "=" * 60)
    print("COLLABORATIVE FILTERING")
    print("=" * 60)
    collab_recommender = CollaborativeRecommender("ratings.csv", "movies.csv")

    for user_id in [1, 4, 8]:
        print(f"\nRecommended for User {user_id}:")
        recs = collab_recommender.recommend(user_id, top_n=5)
        for r in recs:
            print(f"  - {r['title']} ({r['genres']}) | predicted score: {r['predicted_score']}")


if __name__ == "__main__":
    main()
