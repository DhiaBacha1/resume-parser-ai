import argparse
from joblib import load
from .pipeline import load_model, score as _score

def main():
    parser = argparse.ArgumentParser(description="CLI for scoring resumes")
    sub = parser.add_subparsers(dest="cmd")

    p_score = sub.add_parser("score")
    p_score.add_argument("--text", required=True, help="Resume text to score")
    p_score.add_argument("--job", required=True, help="Target job title")

    args = parser.parse_args()
    if args.cmd == "score":
        model = load_model()
        result = _score(args.text, args.job, model)
        print(result)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
