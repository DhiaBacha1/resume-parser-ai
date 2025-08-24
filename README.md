# Resume Parser AI (Beginner-Friendly)

An end-to-end, **GitHub-ready** project that parses resumes, extracts skills, clusters domain-specific concepts, and assigns a **0–10 favorability score** for a given job title.

- **Tech**: Python, NLTK, scikit-learn, FastAPI
- **Dataset**: Kaggle *Resume Dataset* (two columns: `job_title`, `resume`)
- **Goal**: Learn NLP + ship a clean project you can show on your CV and GitHub.

## Quick Start

```bash
# 1) Create and activate a virtual environment (example for macOS/Linux)
python -m venv .venv
source .venv/bin/activate    # On Windows: .venv\Scripts\activate

# 2) Install deps
pip install -r requirements.txt

# 3) Download NLTK data (one-time)
python -m nltk.downloader punkt stopwords wordnet averaged_perceptron_tagger

# 4) Put your dataset at: data/resumes.csv
#    with columns: job_title,resume

# 5) Train the model
python -m resume_parser.pipeline train --dataset data/resumes.csv

# 6) Score a single resume string for a target job
python -m resume_parser.cli score --text "I have 3 years of SQL, Python, Pandas, Power BI..." --job "Data Analyst"

# 7) Run the API
uvicorn api.main:app --reload
# POST http://127.0.0.1:8000/score  with JSON: {"text":"...", "target_job":"Data Analyst"}
```

## How it works (high level)
1. **Preprocess** resume text (clean → tokenize → lemmatize → stopword removal) with NLTK.
2. Create **TF-IDF** features (1–2 grams). Reduce with **LSA** (TruncatedSVD) for context.
3. For each `job_title`, learn **k-means clusters** over resumes → derive **skill clusters** (top n terms).
4. Build a **class centroid** and **cluster centroids** for each job title.
5. For a new resume + target job title, compute:
   - cosine similarity to the **class centroid**,
   - best-match similarity to any **cluster centroid**,
   - coverage over **top skill terms**.
6. Combine these into a **0–10 score**, plus an **explanation** (matched clusters + top matched skills).

## Repo Layout
```
resume-parser-ai/
├── configs/
├── data/
│   └── .gitkeep
├── models/
├── notebooks/
├── src/
│   ├── api/
│   │   └── main.py
│   └── resume_parser/
│       ├── __init__.py
│       ├── preprocessing.py
│       ├── features.py
│       ├── clustering.py
│       ├── scoring.py
│       └── pipeline.py
├── tests/
│   ├── test_preprocessing.py
│   └── test_scoring.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Notes
- This is **beginner-friendly**. Start with defaults, then iterate:
  - Try changing `ngram_range`, `min_df`, SVD `n_components`, and number of clusters.
  - Add a custom **skills lexicon** later to complement automated discovery.
  - Replace TF-IDF+LSA with **sentence embeddings** in v2.

## Dataset
Download the Kaggle *Resume Dataset* and save it as `data/resumes.csv` with columns:
- `job_title`
- `resume`

## Scoring (0–10)
```
score = 10 * [ 0.6 * cosine(class_centroid, resume_vec)
             + 0.3 * max_k cosine(cluster_k, resume_vec)
             + 0.1 * skill_coverage ]
score is clipped to [0, 10]
```
