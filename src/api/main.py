
from fastapi import FastAPI
from pydantic import BaseModel
from joblib import load
from resume_parser.pipeline import load_model, score as _score
from resume_parser.preprocessing import normalize

app = FastAPI(title="Resume Parser AI")

class ScoreRequest(BaseModel):
    text: str
    target_job: str

@app.on_event("startup")
def _load():
    app.state.model = load_model()

@app.post("/score")
def score(req: ScoreRequest):
    # normalize input but keep raw for token matching
    txt = normalize(req.text)
    result = _score(txt, req.target_job, app.state.model)
    return result

@app.get("/health")
def health():
    return {"status":"ok"}
