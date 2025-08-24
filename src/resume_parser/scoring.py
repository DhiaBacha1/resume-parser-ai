from typing import Dict, Any, List
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def skill_coverage(resume_terms: List[str], target_terms: List[str]) -> float:
    if not resume_terms or not target_terms:
        return 0.0
    resume_set = set(resume_terms)
    target_set = set(t for t in target_terms if len(t) > 2)
    cov = len(resume_set & target_set) / max(1, len(target_set))
    return float(cov)

def score_from_components(cls_sim: float, cluster_sim: float, coverage: float) -> float:
    score = 10.0 * (0.6 * cls_sim + 0.3 * cluster_sim + 0.1 * coverage)
    return float(np.clip(score, 0.0, 10.0))

def explain_matches(resume_terms: List[str], cluster_terms: List[str], top_n: int = 10) -> List[str]:
    # return top-n matched skill terms
    matches = [t for t in cluster_terms if t in set(resume_terms)]
    return matches[:top_n]
