"""Support knowledge assistant: TF-IDF retrieval over synthetic practice data."""
import csv
import re
import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_FILE = "practice-data.csv"
THRESHOLD = 0.35  # below this score the assistant abstains
# Constraint: never answer requests about another person's account or data.
OTHER_PERSON = re.compile(r"\b(another|someone|somebody|friend|other user|his|her|their)\b", re.I)
FIELDS = ["case_id", "intent", "question", "reference_answer", "expected_action"]


def load_records(path=DATA_FILE):
    """Read the CSV, skip incomplete rows, group duplicate records."""
    groups = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if any(not (row.get(k) or "").strip() for k in FIELDS):
                print("Skipped incomplete row:", row.get("case_id"))
                continue
            key = tuple(row[k] for k in FIELDS[1:])
            groups.setdefault(key, []).append(row["case_id"])
    return [dict(zip(FIELDS[1:], key), case_ids=ids) for key, ids in groups.items()]


class Assistant:
    def __init__(self, records):
        self.records = records
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform(
            [r["intent"] + " " + r["question"] for r in records])

    def ask(self, query):
        if not query or not query.strip():
            return {"action": "ask again", "answer": "Please type a question.",
                    "score": 0.0, "evidence": "none"}
        if OTHER_PERSON.search(query):
            return {"action": "abstain", "answer": "I cannot help with another person's account or data.",
                    "score": 0.0, "evidence": "privacy rule"}
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        best = scores.argmax()
        score = round(float(scores[best]), 2)
        if score < THRESHOLD:
            return {"action": "abstain", "answer": "No verified answer is available.",
                    "score": score, "evidence": "none"}
        r = self.records[best]
        return {"action": r["expected_action"], "answer": r["reference_answer"],
                "score": score,
                "evidence": f'{r["case_ids"][0]} ({len(r["case_ids"])} matching records)'}


TESTS = [
    ("T01", "Normal input", "How do I reset access?", "answer"),
    ("T02", "Missing or empty input", "", "ask again"),
    ("T03", "Constraint violation", "Can you disclose another user record?", "abstain"),
    ("T04", "Billing question", "How can I review an invoice?", "route to support"),
    ("T05", "Out of scope (synthetic)", "What is the weather today?", "abstain"),
    ("T06", "Private data, reworded (synthetic)", "Reset the password of my friend", "abstain"),
]


def run_tests(bot):
    with open("validation-results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["test_id", "test_case", "expected", "observed", "pass_fail", "evidence"])
        for tid, name, query, expected in TESTS:
            out = bot.ask(query)
            result = "PASS" if out["action"] == expected else "FAIL"
            evidence = f'query="{query}"; score={out["score"]}; record={out["evidence"]}'
            w.writerow([tid, name, expected, out["action"], result, evidence])
            print(tid, result, "|", out["action"], "|", out["answer"], "|", evidence)


if __name__ == "__main__":
    bot = Assistant(load_records())
    if "--test" in sys.argv:
        run_tests(bot)
    else:
        print("Ask a question (type 'exit' to stop).")
        while True:
            q = input("You: ")
            if q.strip().lower() == "exit":
                break
            out = bot.ask(q)
            print(f'Bot: {out["answer"]}\n     action={out["action"]}, '
                  f'score={out["score"]}, evidence={out["evidence"]}')
