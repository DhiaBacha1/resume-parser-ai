
from resume_parser.preprocessing import clean_text, tokenize_lemmatize

def test_clean_and_tokenize():
    raw = "Email me at john.doe@example.com! I love SQL, Python; Pandas + Power-BI."
    cleaned = clean_text(raw)
    toks = tokenize_lemmatize(cleaned)
    assert any(t in toks for t in ["sql", "python", "panda"]), toks
