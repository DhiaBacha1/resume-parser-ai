from typing import Tuple, List, Dict
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

class FeatureBuilder:
    def __init__(self, n_components: int = 100, min_df: int = 5, max_features: int = 20000):
        self.vectorizer = TfidfVectorizer(ngram_range=(1,2), min_df=min_df, max_features=max_features)
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        self.fitted = False

    def fit_transform(self, docs: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        X_tfidf = self.vectorizer.fit_transform(docs)
        X_lsa = self.svd.fit_transform(X_tfidf)
        self.fitted = True
        return X_tfidf, X_lsa

    def transform(self, docs: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        X_tfidf = self.vectorizer.transform(docs)
        X_lsa = self.svd.transform(X_tfidf)
        return X_tfidf, X_lsa

    def top_terms(self, indices: List[int], n: int = 15) -> List[str]:
        # Sum TF-IDF weights over docs and take top terms
        import numpy as np
        summed = np.asarray(self.vectorizer.transform([" ".join(indices)]).sum(axis=0)).ravel()  # not used; placeholder
        # Better approach: expose vocabulary for external ranking; implemented in clustering
        return []
