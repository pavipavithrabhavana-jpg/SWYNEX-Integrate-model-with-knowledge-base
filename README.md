# SWYNEX Task 2: Integrate model with knowledge base

A simulated support knowledge assistant. All data is **synthetic**.

## Tools
Python 3, scikit-learn (TF-IDF + cosine similarity). A retrieval model, not an LLM.

## Workflow
practice-data.csv → skip incomplete rows → group duplicates (24 records, 3 unique) → TF-IDF index → question → privacy rule → best match → score check → reference answer with case_id evidence

## Run
    pip install scikit-learn
    python assistant.py          # chat
    python assistant.py --test   # writes validation-results.csv

## Decisions
- Answers are copied only from reference_answer.
- Score below 0.35: the assistant abstains.
- Questions mentioning another person are refused.

## Validation
6 cases in validation-results.csv; output in test-log.txt.
In the first run, "Reset the password of my friend" failed (it returned the reset answer). A privacy rule was added and all tests were re-run.

## Assumptions
The supplied data is the only source of truth. Questions are in English.

## Limitations
- Only 3 unique records.
- Misses synonyms and spelling mistakes.
- The privacy word list can miss rewordings or block harmless questions.
- Threshold chosen by hand, tested on few cases.
