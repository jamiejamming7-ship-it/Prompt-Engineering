import time, re, hashlib 
import numpy as np, ollama

NO_CACHE = {"оценки"}
TTL = {"расписание": 3600, "lxp": 86400,
       "поступление": 86400, "другое": 86400}
VERSION = "router-v1"
DANGER = re.compile(r"\b(не|нет|до|после|начин|заканч|\d+)\w*", re.I)

def normalize(text):
    return " ".join(text.lower().split())

def embed(text):
    v = np.array(ollama.embed(model="nomic-embed-text", input=text)["embeddings"][0])
    return v / np.linalg.norm(v)

class TwoLevelCache:
    def __init__(self, threshold=0.92):
        self.threshold = threshold
        self.exact = {}
        self.items = []
        self.stats = {"l1": 0, "l2": 0, "miss": 0}

    def _key(self, text):
        return hashlib.sha256(f"{VERSION}|{normalize(text)}".encode()).hexdigest()

    def get(self, text):
        now = time.time()
        rec = self.exact.get (self._key(text))
        if rec and rec[2] > now:
            self.stats["l1"] += 1
            return rec[0], rec[1], "L1"
        if self.items:
            q = embed(text)
            sims = [float(v @ q) for v, *_ in self.items]
            i = int(np.argmax(sims))
            v, ans, cat, exp, src = self.items[i]
            risky_new = set(DANGER.findall(text.lower ()))
            same_risky = risky_new == set(DANGER.findall(src.lower()))
            if sims[i] >= self.threshold and exp > now and same_risky:
                self.stats["l2"] += 1
                return ans, cat, "L2"
        self.stats["miss"] += 1 
        return None, None, "MISS"

    def put(self, text, answer, category):
        if category in NO_CACHE:
            return
        exp = time.time() + TTL.get(category, 3600)
        self.exact[self._key(text)] = (answer, category, exp)
        self.items.append((embed(text), answer, category, exp, text))