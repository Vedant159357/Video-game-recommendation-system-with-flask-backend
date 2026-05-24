# 🎮 Video Game Recommendation System

A hybrid recommendation engine that suggests Steam games based on a game you already like — combining content-based filtering and collaborative filtering, served via a Flask web app with live search.

---

## 🖥️ Demo

Type any game name in the search bar and get 10 personalized recommendations instantly.

| Input Game | Sample Recommendations |
|---|---|
| The Witcher® 3: Wild Hunt | Skyrim, Dragon Age: Origins, Gothic 3, Oblivion |
| Counter-Strike | CS:GO, Quake III, Call of Duty 4, Battlefield |
| Assassin's Creed® Odyssey | AC Origins, AC Brotherhood, Far Cry 5 |

---

## 📁 Project Structure

```
game_recommender/
│
├── data/
│   ├── steam.csv                  # Game metadata (genres, tags, ratings)
│   └── steamspy_tag_data.csv      # Community tag weights per game (371 tags)
│
├── models/
│   ├── cosine_sim.pkl             # Content-based similarity matrix
│   ├── collab_sim.pkl             # Collaborative similarity matrix
│   ├── indices.pkl                # Game name → index lookup
│   ├── collab_indices.pkl         # Game name → collab index lookup
│   ├── game_names.pkl             # Game metadata for display
│   └── tags_index.pkl             # Tag matrix index
│
├── templates/
│   └── index.html                 # Flask HTML template with live search
│
├── game_recommender.py            # Model training + similarity computation
├── app.py                         # Flask web application
├── requirements.txt
└── README.md
```

---

## ⚙️ How It Works

### 1. Content-Based Filtering
Each game's genres, tags, developer, and platform are combined into a feature string. TF-IDF vectorizes these strings and cosine similarity finds games with the most similar feature profiles.

```
"Action RPG Open_World CD_Projekt_Red windows" → TF-IDF vector → cosine similarity
```

### 2. Collaborative Filtering
Uses the `steamspy_tag_data.csv` — 371 community-applied tag weights per game. Vectors are normalized and cosine similarity finds games the community tagged similarly, capturing intensity ("heavily RPG" vs "slightly RPG").

### 3. Hybrid Engine
Both similarity scores are averaged with equal 50/50 weight. Games that rank highly in both engines float to the top — the most confident recommendations.

```
hybrid_score = 0.5 × content_score + 0.5 × collab_score
```

---

## 📊 Results

**Witcher 3 Content-Based** → RPG/Story Rich games (max similarity 0.78)

**Witcher 3 Collaborative** → Gothic, Fable, Risen, Oblivion, Elder Scrolls (max 0.90)

**Witcher 3 Hybrid** → Skyrim, Dragon Age, Shadow of War, Oblivion (best results)

The hybrid engine consistently outperforms either engine alone.

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/your-username/game-recommender.git
cd game-recommender
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
Download from [Kaggle - Steam Store Games](https://www.kaggle.com/datasets/nikdavis/steam-store-games) and place `steam.csv` and `steamspy_tag_data.csv` in the `data/` folder.

### 4. Train the model and compute similarity matrices
```bash
python game_recommender.py
```
This generates all `.pkl` files in the `models/` folder. Takes ~60 seconds.

### 5. Run the web app
```bash
python app.py
```
Open `http://127.0.0.1:5000` in your browser.

> Note: First load takes 20–30 seconds as 6 large pkl files load into memory.

---

## 🛠️ Tech Stack

- **Python 3.12**
- **Scikit-learn** — TF-IDF, cosine similarity, normalization
- **Pandas / NumPy** — data manipulation
- **Flask** — web framework
- **Pickle** — model serialization
- **JavaScript** — client-side live search filtering

---

## 📦 Requirements

```
pandas
numpy
scikit-learn
flask
```

---

## 📌 Dataset

[Steam Store Games Dataset](https://www.kaggle.com/datasets/nikdavis/steam-store-games) — 27,075 Steam games with metadata, ratings, and community tag weights.

---

## 🙋 Author

**Vedant Satpute** — CS Student | ML Enthusiast
Building toward an AI/ML engineering career, one project at a time.

---

## 📜 License

This project is open source and available under the [MIT License](LICENSE).