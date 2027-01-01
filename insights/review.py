"""Which errors would a review queue catch?"""

from .figure import Bar, read, report

SOURCE = "reports/predictions.csv"


def triage(data):
    if len({r["id"] for r in data}) != len(data):
        raise ValueError("A review must appear once")
    valid = {"negative", "neutral", "positive"}
    groups = {True: [], False: []}
    for row in data:
        a, b, y = (row[k] for k in ("bert", "tfidf", "label"))
        if not {a, b, y} <= valid:
            raise ValueError("Unexpected class")
        groups[a != b].append(a != y)
    bars = []
    for flag, label in [(True, "Disagree"), (False, "Agree")]:
        n = len(groups[flag])
        errors = sum(groups[flag])
        bars.append(Bar(label, errors, str(errors), f"{n} reviews"))
    return bars


def calculate():
    return triage(read(SOURCE))


if __name__ == "__main__":
    report(
        "Which errors would a review queue catch?",
        "72 synthetic reviews  /  BERT prediction errors",
        calculate(),
    )
