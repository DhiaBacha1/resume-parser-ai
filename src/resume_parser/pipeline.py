import os
import argparse
import json
from typing import Dict, Any, List

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from joblib import dump, load

from .preprocessing import normalize, tokenize_lemmatize
from .features import FeatureBuilder
from .clustering import kmeans_clusters, cluster_top_terms, class_centroid
from .scoring import score_from_components, skill_coverage, explain_matches

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "..", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

def train(dataset_path: str, text_col: str = "resume", label_col: str = "job_title") -> str:
    df = pd.read_csv(dataset_path)
    assert text_col in df.columns and label_col in df.columns, f"Dataset must have columns: {label_col},{text_col}"
    df = df[[label_col, text_col]].dropna()
    df[text_col] = df[text_col].astype(str).apply(normalize)

    fb = FeatureBuilder()
    X_tfidf, X_lsa = fb.fit_transform(df[text_col].tolist())

    model: Dict[str, Any] = {
        "vectorizer": fb.vectorizer,
        "svd": fb.svd,
        "label_col": label_col,
        "text_col": text_col,
        "job_titles": {},
        "global": {},
    }

    # Per job title artifacts
    for job in df[label_col].unique():
        idx = df.index[df[label_col] == job].tolist()
        Xj_tfidf = X_tfidf[idx]
        Xj_lsa = X_lsa[idx]

        km = kmeans_clusters(Xj_lsa)
        top_terms = cluster_top_terms(km, Xj_tfidf, fb.vectorizer, top_n=20)
        cls_centroid = class_centroid(Xj_tfidf)

        model["job_titles"][job] = {
            "kmeans": km,
            "class_centroid": cls_centroid,
            "cluster_top_terms": top_terms,
        }

    # Global centroids for fallback
    model["global"]["class_centroid"] = class_centroid(X_tfidf)

    out_path = os.path.join(MODEL_DIR, "resume_model.joblib")
    dump(model, out_path)
    return out_path

def load_model(path: str = None) -> Dict[str, Any]:
    if path is None:
        path = os.path.join(MODEL_DIR, "resume_model.joblib")
    return load(path)

def score(text: str, target_job: str, model: Dict[str, Any]) -> Dict[str, Any]:
    vec = model["vectorizer"].transform([text])
    vec_lsa = model["svd"].transform(vec)

    # default/fallback artifacts
    global_cls_centroid = model["global"]["class_centroid"]

    if target_job in model["job_titles"]:
        job_art = model["job_titles"][target_job]
        km = job_art["kmeans"]
        cls_centroid = job_art["class_centroid"]
        cluster_terms_map = job_art["cluster_top_terms"]
    else:
        # Unknown job: use global centroid, and empty clusters/terms
        km = None
        cls_centroid = global_cls_centroid
        cluster_terms_map = {}

    # components
    cls_sim = float(cosine_similarity(vec, cls_centroid).ravel()[0])
    cluster_sim = 0.0
    best_cluster_terms: List[str] = []
    if km is not None:
        from sklearn.metrics.pairwise import cosine_similarity
        sims = cosine_similarity(vec_lsa, km.cluster_centers_).ravel()
        best = int(np.argmax(sims))
        cluster_sim = float(sims[best])
        best_cluster_terms = cluster_terms_map.get(best, [])

    resume_terms = tokenize_lemmatize(text)
    coverage = skill_coverage(resume_terms, best_cluster_terms)

    final_score = score_from_components(cls_sim, cluster_sim, coverage)
    explanation = {
        "class_similarity": round(cls_sim, 4),
        "best_cluster_similarity": round(cluster_sim, 4),
        "skill_coverage": round(coverage, 4),
        "matched_terms": [t for t in best_cluster_terms if t in set(resume_terms)][:10],
        "target_job_title_used": target_job if target_job in model["job_titles"] else "GLOBAL_FALLBACK",
    }

    return {"score": round(final_score, 2), "explanation": explanation}

def main():
    parser = argparse.ArgumentParser(description="Resume Parser AI Pipeline")
    sub = parser.add_subparsers(dest="cmd")

    p_train = sub.add_parser("train")
    p_train.add_argument("--dataset", required=True, help="Path to CSV with columns: job_title,resume")
    p_train.add_argument("--text_col", default="resume")
    p_train.add_argument("--label_col", default="job_title")

    args = parser.parse_args()

    if args.cmd == "train":
        out = train(args.dataset, text_col=args.text_col, label_col=args.label_col)
        print(out)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
