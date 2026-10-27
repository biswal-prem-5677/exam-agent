import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

GRADER_FEATURES = ["tfidf_cosine", "keyword_recall", "keyword_precision",
                   "jaccard", "bigram_overlap", "length_ratio"]

def tokens(text):
    return re.findall(r"[a-z0-9]+", str(text).lower())

def content_words(text):
    return [w for w in tokens(text) if w not in ENGLISH_STOP_WORDS]

def grading_features(reference, student, tfidf):
    """Compare a student answer with the reference answer and return 6 numeric features."""
    r, s = content_words(reference), content_words(student)
    rs, ss = set(r), set(s)
    inter = rs & ss
    recall = len(inter) / max(len(rs), 1)                  # how many key words the student covered
    precision = len(inter) / max(len(ss), 1)               # how much of the student answer is relevant
    jaccard = len(inter) / max(len(rs | ss), 1)
    rb, sb = set(zip(r, r[1:])), set(zip(s, s[1:]))
    bigram = len(rb & sb) / max(len(rb), 1)                # phrase level overlap
    vec = tfidf.transform([str(reference), str(student)])  # rows are L2-normalised, so dot product = cosine
    cosine = float(vec[0].multiply(vec[1]).sum())
    length_ratio = min(len(tokens(student)) / max(len(tokens(reference)), 1), 2.0)
    return [cosine, recall, precision, jaccard, bigram, length_ratio]
