"""Train a TF-IDF nearest-centroid baseline or score English text."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from math import log, sqrt
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
STOP = set("""a about after all am an and are at be because being by could day did
do for from had have he her his how i in is it left made me my of on our people
see she so something that the their them they this to us was we were what when
will with work yesterday you your feel felt fills filled up""".split())
NEG = {"not", "never", "no", "hardly", "cannot"}


def terms(text):
    result = []
    negate = False
    for token in re.findall(
        r"[a-z]+(?:'[a-z]+)?|[.!?,;:]", text.lower().replace("’", "'")
    ):
        if token in NEG or token.endswith("n't"):
            negate = True
        elif not token.isalpha() and "'" not in token:
            negate = False
        elif token not in STOP:
            result.append("not_" + token if negate else token)
            negate = False
    return result


def unit(weights):
    norm = sqrt(sum(v * v for v in weights.values())) or 1
    return {k: v / norm for k, v in weights.items()}


def vector(tokens, idf):
    return unit(
        {k: (1 + log(n)) * idf[k] for k, n in Counter(tokens).items() if k in idf}
    )


def train(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["label", "text"]:
            raise ValueError("Expected header label,text")
        records = []
        for row in reader:
            label = (row["label"] or "").strip()
            tokens = terms(row["text"] or "")
            if (
                None in row
                or not tokens
                or not re.fullmatch("[a-z]+", label)
                or label == "uncertain"
            ):
                raise ValueError(f"Invalid example near line {reader.line_num}")
            records.append((label, tokens))
    if len({k for k, _ in records}) < 2:
        raise ValueError("Provide at least two emotion labels")
    counts = Counter(word for _, tokens in records for word in set(tokens))
    idf = {k: 1 + log((1 + len(records)) / (1 + v)) for k, v in counts.items()}
    centers = defaultdict(Counter)
    for label, tokens in records:
        centers[label].update(vector(tokens, idf))
    return {
        "idf": idf,
        "centers": {k: unit(v) for k, v in sorted(centers.items())},
        "stop": sorted(STOP),
        "neg": sorted(NEG),
        "minimum": 0.10,
        "margin": 0.04,
    }


def classify(text, model):
    x = vector(terms(text), model["idf"])
    scores = {
        label: sum(weight * center.get(term, 0) for term, weight in x.items())
        for label, center in model["centers"].items()
    }
    first, second = sorted(scores, key=scores.get, reverse=True)[:2]
    uncertain = (
        scores[first] < model["minimum"]
        or scores[first] - scores[second] < model["margin"]
    )
    return {
        "label": "uncertain" if uncertain else first,
        "scores": {k: round(v, 4) for k, v in scores.items()},
        "matched": sorted(x),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "text", nargs="?", help="Pass a paragraph or pipe text on stdin"
    )
    parser.add_argument("--data", type=Path, default=ROOT / "examples.csv")
    parser.add_argument(
        "--export", type=Path, help="Write browser weights instead of scoring"
    )
    args = parser.parse_args()
    try:
        model = train(args.data)
        if args.export:
            args.export.write_text(
                "const model = " + json.dumps(model, sort_keys=True) + ";\n",
                encoding="utf-8",
            )
        else:
            result = classify(
                args.text if args.text is not None else sys.stdin.read(), model
            )
            print(json.dumps(result, indent=2))
    except (OSError, ValueError, csv.Error) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
