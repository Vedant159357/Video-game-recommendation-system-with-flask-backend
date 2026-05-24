from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# ── Load Models ───────────────────────────────────────────────────────────
cosine_sim = pickle.load(open('models/cosine_sim.pkl', 'rb'))
collab_sim = pickle.load(open('models/collab_sim.pkl', 'rb'))
indices = pickle.load(open('models/indices.pkl', 'rb'))
collab_indices = pickle.load(open('models/collab_indices.pkl', 'rb'))
tags_index = pickle.load(open('models/tags_index.pkl', 'rb'))

# new
game_records = pickle.load(open('models/game_names.pkl', 'rb'))
game_df = pd.DataFrame(game_records)
all_games = sorted(game_df['name'].tolist())



# ── Hybrid Logic ──────────────────────────────────────────────────────────
def recommend_hybrid(game_name, n=10):
    content_scores = {}
    if game_name in indices:
        idx = indices[game_name]
        for i, score in enumerate(cosine_sim[idx]):
            name = game_df['name'].iloc[i]
            if name != game_name:
                content_scores[name] = score

    collab_scores = {}
    if game_name in collab_indices:
        idx = collab_indices[game_name]
        for i, score in enumerate(collab_sim[idx]):
            name = tags_index[i]
            if name != game_name:
                collab_scores[name] = score

    all_names = set(content_scores.keys()) | set(collab_scores.keys())
    hybrid_scores = {}
    for game in all_names:
        c = content_scores.get(game, 0)
        t = collab_scores.get(game, 0)
        hybrid_scores[game] = round(0.5 * c + 0.5 * t, 3)

    top = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)[:n]
    results = []
    for name, score in top:
        row = game_df[game_df['name'] == name]
        genres = row['genres'].values[0] if len(row) else 'N/A'
        tags = row['steamspy_tags'].values[0] if len(row) else 'N/A'
        results.append({'name': name, 'score': score, 'genres': genres, 'tags': tags})
    return results

# ── Routes ────────────────────────────────────────────────────────────────
@app.route('/', methods=['GET', 'POST'])
def index():
    recommendations = []
    selected_game = None

    if request.method == 'POST':
        selected_game = request.form.get('game')
        if selected_game:
            recommendations = recommend_hybrid(selected_game)

    return render_template('index.html',
                           all_games=all_games,
                           recommendations=recommendations,
                           selected_game=selected_game)

if __name__ == '__main__':
    app.run(debug=True)