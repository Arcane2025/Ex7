"""
Option 2 - Search for combined audio and text files (ASR + text) using phoneme-3grams

A.1 Create 2 short clean text documents and 2 ASR documents (noisy transcripts).
A.2 Insert ASR errors in words that appear in the query (diverse errors across docs).
A.3 Create a clean query (3-4 words) - query has NO errors.

B. Index phoneme 3-grams (triplets).
C. Convert query to phoneme 3-grams.
D. Retrieve closest documents using cosine similarity.
E. Present results.

Notes:
- Self-contained: uses a simple rule-based grapheme-to-phoneme approximation
  (no external G2P/phoneme libraries needed).
"""

import re
import numpy as np
import pandas as pd


# -----------------------------
# A. Input documents (2 text + 2 ASR)
# -----------------------------
DOCS = [
    {"doc_id": "T1", "source": "TEXT",
     "content": "The team won the match after a late goal and strong defense."},

    {"doc_id": "T2", "source": "TEXT",
     "content": "The coach praised the team for discipline and smart passing."},

    {"doc_id": "A1", "source": "ASR",
     # ASR errors: team->teem, goal->gole, defense->defence
     "content": "the teem won the match after a late gole and strong defence"},

    {"doc_id": "A2", "source": "ASR",
     # ASR errors: coach->coch, passing->pasing, match->mash
     "content": "the coch praised the team for discipline and smart pasing in the mash"},
]

# A.3 Clean query (contains words that may be erroneous in ASR docs)
QUERY = "team coach match goal"


# -----------------------------
# Simple grapheme-to-phoneme approximation
# -----------------------------
MULTI_RULES = [
    ("tion", "SH AH N"),
    ("ch", "CH"),
    ("sh", "SH"),
    ("th", "TH"),
    ("ph", "F"),
    ("ng", "NG"),
    ("ck", "K"),
    ("qu", "KW"),
    ("oo", "UW"),
    ("ee", "IY"),
    ("ea", "IY"),
    ("ai", "EY"),
    ("ay", "EY"),
    ("oa", "OW"),
    ("ow", "AW"),
    ("gh", "G"),
]

LETTER_TO_PHONEME = {
    "a": "AH", "b": "B", "c": "K", "d": "D", "e": "EH", "f": "F",
    "g": "G", "h": "HH", "i": "IH", "j": "JH", "k": "K", "l": "L",
    "m": "M", "n": "N", "o": "AA", "p": "P", "q": "K", "r": "R",
    "s": "S", "t": "T", "u": "UH", "v": "V", "w": "W", "x": "KS",
    "y": "Y", "z": "Z"
}

STOPWORDS = {"the", "a", "an", "and", "for", "after", "in", "of", "to", "is", "was"}


def tokenize(text: str):
    return re.findall(r"[a-z]+", text.lower())


def word_to_phonemes(word: str) -> str:
    w = word.lower()
    phonemes = []
    i = 0
    while i < len(w):
        matched = False
        for pat, repl in MULTI_RULES:
            if w.startswith(pat, i):
                phonemes.extend(repl.split())
                i += len(pat)
                matched = True
                break
        if matched:
            continue
        ch = w[i]
        if ch in LETTER_TO_PHONEME:
            phonemes.append(LETTER_TO_PHONEME[ch])
        i += 1
    return " ".join(phonemes)


def text_to_phoneme_sequence(text: str) -> str:
    toks = [t for t in tokenize(text) if t not in STOPWORDS]
    phoneme_words = []
    for t in toks:
        ph = word_to_phonemes(t)
        if ph.strip():
            phoneme_words.append(ph)
    # '|' token acts as word boundary marker
    return " | ".join(phoneme_words)


def phoneme_3grams(phoneme_seq: str):
    toks = phoneme_seq.split()
    if len(toks) < 3:
        return []
    return [" ".join(toks[i:i+3]) for i in range(len(toks) - 2)]


def build_vocab_and_vectors(doc_phonemes, query_phonemes):
    grams_all = []
    for ph in doc_phonemes:
        grams_all.extend(phoneme_3grams(ph))
    grams_all.extend(phoneme_3grams(query_phonemes))
    vocab = sorted(set(grams_all))
    idx = {g: i for i, g in enumerate(vocab)}

    X = np.zeros((len(doc_phonemes), len(vocab)), dtype=float)
    for r, ph in enumerate(doc_phonemes):
        for g in phoneme_3grams(ph):
            X[r, idx[g]] += 1.0

    qv = np.zeros(len(vocab), dtype=float)
    for g in phoneme_3grams(query_phonemes):
        qv[idx[g]] += 1.0

    return vocab, X, qv


def cosine_scores(X, qv):
    qn = np.linalg.norm(qv)
    Xn = np.linalg.norm(X, axis=1)
    denom = Xn * qn
    denom[denom == 0] = 1.0
    return (X @ qv) / denom


def main():
    doc_ph = [text_to_phoneme_sequence(d["content"]) for d in DOCS]
    query_ph = text_to_phoneme_sequence(QUERY)

    vocab, X, qv = build_vocab_and_vectors(doc_ph, query_ph)
    scores = cosine_scores(X, qv)
    order = np.argsort(-scores)

    print("===== Combined Audio+Text Search using Phoneme-3grams =====\n")
    print(f"Query (clean): {QUERY}")
    print(f"Query phoneme sequence: {query_ph}")
    q_grams = phoneme_3grams(query_ph)
    print(f"Query phoneme-3grams (first 20): {q_grams[:20]}")
    print(f"Vocabulary size (unique phoneme-3grams): {len(vocab)}\n")

    df = pd.DataFrame({
        "doc_id": [d["doc_id"] for d in DOCS],
        "source": [d["source"] for d in DOCS],
        "content": [d["content"] for d in DOCS],
        "phoneme_seq": doc_ph,
        "cosine_score": scores
    }).iloc[order].reset_index(drop=True)

    print("===== RANKED RESULTS =====")
    with pd.option_context("display.max_colwidth", 85, "display.float_format", "{:.4f}".format):
        print(df[["doc_id", "source", "content", "cosine_score"]].to_string(index=False))

    print("\n===== DEBUG: PHONEME SEQUENCES (docs) =====")
    for row in df.itertuples(index=False):
        print(f"{row.doc_id} ({row.source}) phonemes: {row.phoneme_seq}")


if __name__ == "__main__":
    main()
