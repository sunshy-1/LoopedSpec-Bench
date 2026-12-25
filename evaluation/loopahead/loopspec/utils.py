import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from collections import Counter, defaultdict

DEPTHS = {"r1": 1, "r2": 2, "r12": 2, "delta12": 2, "r4": 4}
DEPTH_INDEX = {1: 0, 2: 1, 4: 2}

def read_json(path):
    return json.loads(Path(path).read_text())

def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)

def created_at():
    return datetime.now(timezone.utc).isoformat()

def normalize_question(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())

def question_grams(text):
    tokens = re.findall("\\w+|[^\\w\\s]", normalize_question(text))
    return {tuple(tokens[i : i + 5]) for i in range(len(tokens) - 4)}

def common_grams(texts, fraction=0.2):
    counts = Counter((gram for text in texts for gram in question_grams(text)))
    return {gram for (gram, count) in counts.items() if count >= len(texts) * fraction}

class QuestionIndex:

    def __init__(self):
        self.exact = {}
        self.features = {}
        self.inverted = defaultdict(set)

    def match(self, text, ignored=()):
        normalized = normalize_question(text)
        if normalized in self.exact:
            return dict(kind="normalized_exact", reference=self.exact[normalized], score=1.0)
        grams = question_grams(text).difference(ignored)
        shared = Counter((key for gram in grams for key in self.inverted.get(gram, ())))
        for key in sorted(shared):
            count = shared[key]
            if count < 8:
                continue
            score = count / (len(grams) + len(self.features[key]) - count)
            if score >= 0.9:
                return dict(kind="content_5gram_jaccard", reference=key, score=score)
        return None

    def add(self, key, text, ignored=()):
        assert key not in self.features, key
        self.exact.setdefault(normalize_question(text), key)
        grams = question_grams(text).difference(ignored)
        self.features[key] = grams
        for gram in grams:
            self.inverted[gram].add(key)
