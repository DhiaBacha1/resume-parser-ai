from typing import Dict, List, Any
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

def choose_k(n_docs: int) -> int:
    return int(np.clip(np.sqrt(max(n_docs, 2)), 2, 8))

def kmeans_clusters(X_lsa: np.ndarray, k: int = None) -> KMeans:
    if k is None:
        k = choose_k(X_lsa.shape[0])
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    km.fit(X_lsa)
    return km

def cluster_top_terms(km: KMeans, X_tfidf, vectorizer, top_n: int = 12) -> Dict[int, List[str]]:
    # For each cluster, compute centroid in TF-IDF space and get top terms
    centroids = []
    for c in range(km.n_clusters):
        idx = np.where(km.labels_ == c)[0]
        if len(idx) == 0:
            centroids.append(None)
            continue
        centroid = X_tfidf[idx].mean(axis=0)  # sparse mean
        centroids.append(centroid)

    top_terms = {}
    feature_names = np.array(vectorizer.get_feature_names_out())
    for c, centroid in enumerate(centroids):
        if centroid is None:
            top_terms[c] = []
            continue
        arr = np.asarray(centroid).ravel()
        top_idx = arr.argsort()[::-1][:top_n]
        top_terms[c] = feature_names[top_idx].tolist()
    return top_terms

def class_centroid(X_tfidf) -> Any:
    return X_tfidf.mean(axis=0)

def cosine_to_centroids(vec_lsa: np.ndarray, km: KMeans) -> float:
    sims = cosine_similarity(vec_lsa.reshape(1, -1), km.cluster_centers_).ravel()
    return float(np.max(sims)) if sims.size else 0.0
