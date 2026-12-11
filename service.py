import time
from router import Router 
from cache import TwoLevelCache

router = Router()
router.load("router_tuned.json")

class Service:
    def __init__(self, use_cache=True, threshold=0.92):
       self.cache = TwoLevelCache(threshold) if use_cache else None
       self.model_calls = 0
    
    def handle(self, text):
        t0 = time.time()
        if self.cache:
            ans, cat, src = self.cache.get(text)
            if ans is not None:
                return ans, cat, src, time.time() - t0
        pred = router(text=text)
        self.model_calls += 1
        if self.cache:
            self.cache.put(text, pred.answer, pred.category)
        return pred.answer, pred.category, "MODEL", time.time() - t0