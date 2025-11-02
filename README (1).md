# Netflix Recommendation System — Full Pipeline

This project builds an **end-to-end Netflix Recommendation System** that combines **data cleaning**, **exploratory data analysis (EDA)**, **content-based filtering**, **collaborative filtering**, and a **hybrid recommendation model**.  
It also includes **natural-language explanations** for each recommendation to make the system interpretable.

---

## 🧠 Project Highlights
- **Data Cleaning & Preprocessing**
  - Removes duplicates, fills missing values, and normalizes genre and cast fields.
  - Creates a unified text field (`soup`) combining title, description, cast, director, and genre information.

- **Exploratory Data Analysis (EDA)**
  - 📊 Release year distribution  
  - 🎬 Movie vs. TV Show count  
  - 🎭 Top 20 genres  
  - 🔠 Top TF-IDF terms  
  - 🌀 PCA visualization of content embeddings

- **Content-Based Filtering**
  - Uses **TF-IDF (Term Frequency–Inverse Document Frequency)** to vectorize metadata.
  - Applies **TruncatedSVD** to reduce dimensionality and create dense semantic embeddings.

- **Collaborative Filtering (CF)**
  - Supports real or synthetic user-item interactions.
  - Learns user and item latent factors via **matrix factorization (SVD)**.

- **Hybrid Recommendation Model**
  - Merges content and CF embeddings into a unified hybrid representation.
  - Adjustable blending factor **`ALPHA`** controls how much weight each model contributes.
  - Includes a small **alpha sweep demo** to visualize the effect of content vs CF emphasis.

- **Explainable Recommendations**
  - Identifies top overlapping TF-IDF terms between recommended titles.
  - Generates **natural-language explanations**, e.g.  
    > “Recommended because it shares themes: time travel; shared keywords: sci-fi, 80s.”

- **Fast Nearest-Neighbor Search**
  - Uses **FAISS** (if available) for efficient vector search.
  - Falls back to **sklearn NearestNeighbors** for local testing.

- **Model Saving**
  - All trained artifacts (TF-IDF, SVDs, hybrid vectors, indices) are saved under  
    `/mnt/data/netflix_full_pipeline_models/`

---

## 🧩 Project Structure
```
├── Netflix_Recommendation_Full_Pipeline.ipynb   # Main notebook (complete pipeline)
├── netflix_titles.csv                            # Dataset (if available)
├── /mnt/data/netflix_full_pipeline_models/       # Saved model artifacts
│   ├── tfidf.pkl
│   ├── svd_content.pkl
│   ├── svd_cf.pkl
│   ├── svd_final.pkl
│   ├── hybrid_vecs.pkl
│   ├── nn_hybrid.pkl / faiss_index.index
│   └── titles_small.csv
└── README.md
```

---

## ⚙️ Setup Instructions

### 1. Clone this repository
```bash
git clone https://github.com/vasudha30/netflix-recommendation-system.git
cd netflix-recommendation-system
```

### 2. Create & activate a virtual environment
```bash
python -m venv venv
source venv/bin/activate    # or venv\Scripts\activate on Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```
If you want to enable FAISS for fast search:
```bash
pip install faiss-cpu
```

### 4. Open the notebook
```bash
jupyter notebook Netflix_Recommendation_Full_Pipeline.ipynb
```

---

## 🧪 How to Use
1. Run all cells in the notebook sequentially.
2. Optionally upload a `user_interactions.csv` (columns: `user_id, item_id, count`) to use real collaborative filtering data.
3. Modify the `ALPHA` parameter to tune content vs collaborative balance.
4. Run:
   ```python
   recommend_with_explanations("Stranger Things", n=5)
   ```
   Example output:
   ```
   - Dark (2017)
     explanation: Recommended because it has shared themes/genres: sci-fi, time travel; shared keywords: mystery, thriller.
   ```

---

## 📊 Visualizations
The notebook auto-generates the following:
- Release year histogram
- Movie vs TV Show count
- Top 20 genres
- Top TF-IDF terms
- PCA scatter (2D projection of content embeddings)

---

## 💾 Saved Artifacts
After running, the following are saved automatically:
- TF-IDF and SVD models
- Hybrid latent vectors
- FAISS/Sklearn NN index
- A small CSV of top titles for quick lookups

---

## 🧰 Technologies Used
- **Python 3.x**
- **Pandas**, **NumPy**, **Matplotlib**
- **Scikit-learn**
- **FAISS** *(optional)*
- **Jupyter Notebook**

---

## 🧠 Future Improvements
- Add personalized recommendations per user (user embeddings).
- Integrate popularity ranking for cold-start items.
- Create a lightweight **Streamlit/Gradio** app for interactive recommendations.
- Evaluate using metrics (Precision@K, Recall, NDCG).

---

## 🤝 Contributing
1. Fork the repository  
2. Create a feature branch (`git checkout -b feature-name`)  
3. Commit your changes  
4. Push and create a pull request  

---

## 🧑‍💻 Author
**Vasudha Thorat**  
📧 *http://www.linkedin.com/in/vasudha-thorat-4a6010176*  
🎓 Data Analyst | Machine Learning Enthusiast | SQL & Power BI Expert  

---

## ⭐ If you like this project
Please ⭐ **star the repository** and share it with others who want to learn recommender systems!
