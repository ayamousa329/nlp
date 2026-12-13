import re, math
from collections import Counter
from .preprocessing import clean_text

def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", str(text)) if len(s.split()) >= 4]

def sentence_scores(text, method="tfidf"):
    sents = split_sentences(text)
    if not sents: return []
    docs = [clean_text(s).split() for s in sents]
    df = Counter(w for doc in docs for w in set(doc))
    n = len(docs)
    scores = []
    for doc in docs:
        tf = Counter(doc)
        if method == "luhn":
            weights = [tf[w] for w in doc if tf[w] > 1]
            score = (sum(weights)**2 / max(len(doc),1)) if weights else 0
        else:
            score = sum((1 + math.log(tf[w])) * math.log((n+1)/(df[w]+1)) for w in tf)
            score /= max(len(doc),1)
        scores.append(score)
    return list(zip(sents, scores))

def extractive_summary(text, method="tfidf", max_sentences=3):
    ranked = sorted(enumerate(sentence_scores(text, method)), key=lambda x: x[1][1], reverse=True)
    chosen = sorted(ranked[:max_sentences], key=lambda x: x[0])
    return " ".join(item[1][0] for item in chosen)
