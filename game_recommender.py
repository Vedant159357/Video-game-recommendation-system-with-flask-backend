import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
import pickle

# ── Load Data ──────────────────────────────────────────────────────────────
df = pd.read_csv('data/steam.csv')
tags = pd.read_csv('data/steamspy_tag_data.csv')

# ── Fix Missing Values ─────────────────────────────────────────────────────
df['developer'] = df['developer'].fillna('unknown')

# ── Combine Features for Content-Based ────────────────────────────────────
def combine_features(row):
    genres = row['genres'].replace(';', ' ')
    tags_str = row['steamspy_tags'].replace(';', ' ')
    developer = row['developer'].replace(' ', '_')
    platforms = row['platforms'].replace(';', ' ')
    return f"{genres} {tags_str} {developer} {platforms}"

df['combined'] = df.apply(combine_features, axis=1)

# ── TF-IDF + Content Similarity ────────────────────────────────────────────
tfidf = TfidfVectorizer(max_features=5000)
tfidf_matrix = tfidf.fit_transform(df['combined'])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
indices = pd.Series(df.index, index=df['name']).drop_duplicates()

# ── Content-Based Recommendation ──────────────────────────────────────────
def recommend_content(game_name, n=10):
    if game_name not in indices:
        print(f"Game '{game_name}' not found in database.")
        return
    idx = indices[game_name]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:n+1]
    game_indices = [i[0] for i in sim_scores]
    recommended = df[['name', 'genres', 'steamspy_tags']].iloc[game_indices].copy()
    recommended['similarity'] = [round(i[1], 3) for i in sim_scores]
    print(f"\nGames similar to '{game_name}':")
    print(recommended.to_string(index=False))

# ── Collaborative Filtering via Tag Vectors ────────────────────────────────
tags_merged = tags.merge(df[['appid', 'name']], on='appid', how='inner')
tags_merged = tags_merged.set_index('name')
tags_matrix = tags_merged.drop(columns=['appid'])

tags_normalized = normalize(tags_matrix.values)
collab_sim = cosine_similarity(tags_normalized)
collab_indices = pd.Series(range(len(tags_matrix)), index=tags_matrix.index).drop_duplicates()

# ── Collaborative Recommendation ──────────────────────────────────────────
def recommend_collab(game_name, n=10):
    if game_name not in collab_indices:
        print(f"Game '{game_name}' not found in tags database.")
        return
    idx = collab_indices[game_name]
    sim_scores = list(enumerate(collab_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:n+1]
    recommended_names = [tags_matrix.index[i[0]] for i in sim_scores]
    similarities = [round(i[1], 3) for i in sim_scores]
    result = pd.DataFrame({'name': recommended_names, 'similarity': similarities})
    print(f"\n[Collab] Games similar to '{game_name}':")
    print(result.to_string(index=False))

# ── Hybrid Recommendation ─────────────────────────────────────────────────
def recommend_hybrid(game_name, n=10):
    if game_name not in indices and game_name not in collab_indices:
        print(f"Game '{game_name}' not found.")
        return

    content_scores = {}
    if game_name in indices:
        idx = indices[game_name]
        for i, score in enumerate(cosine_sim[idx]):
            name = df['name'].iloc[i]
            if name != game_name:
                content_scores[name] = score

    collab_scores = {}
    if game_name in collab_indices:
        idx = collab_indices[game_name]
        for i, score in enumerate(collab_sim[idx]):
            name = tags_matrix.index[i]
            if name != game_name:
                collab_scores[name] = score

    all_games = set(content_scores.keys()) | set(collab_scores.keys())
    hybrid_scores = {}
    for game in all_games:
        c = content_scores.get(game, 0)
        t = collab_scores.get(game, 0)
        hybrid_scores[game] = 0.5 * c + 0.5 * t

    top_games = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)[:n]
    result = pd.DataFrame(top_games, columns=['name', 'hybrid_score'])
    result['hybrid_score'] = result['hybrid_score'].round(3)
    print(f"\n[Hybrid] Games similar to '{game_name}':")
    print(result.to_string(index=False))

# ── Test ──────────────────────────────────────────────────────────────────
recommend_content("Counter-Strike")
recommend_content("The Witcher® 3: Wild Hunt")
recommend_collab("Counter-Strike")
recommend_collab("The Witcher® 3: Wild Hunt")
recommend_hybrid("Counter-Strike")
recommend_hybrid("The Witcher® 3: Wild Hunt")

# ── Save Models ───────────────────────────────────────────────────────────
with open('models/cosine_sim.pkl', 'wb') as f:
    pickle.dump(cosine_sim, f)

with open('models/collab_sim.pkl', 'wb') as f:
    pickle.dump(collab_sim, f)

# new - save as plain dicts
with open('models/indices.pkl', 'wb') as f:
    pickle.dump(indices.to_dict(), f)

with open('models/collab_indices.pkl', 'wb') as f:
    pickle.dump(collab_indices.to_dict(), f)

# new - save as list of dicts
with open('models/game_names.pkl', 'wb') as f:
    pickle.dump(df[['name', 'genres', 'steamspy_tags']].to_dict('records'), f)

with open('models/tags_index.pkl', 'wb') as f:
    pickle.dump(tags_matrix.index.tolist(), f)

print("\nAll models saved.")