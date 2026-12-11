import random 
from requests_data import DATA
from service import Service

PARAPHRASES = [
    ("Какое расписание на следующую неделю, где глянуть?", "расписание"),
    ("Будут ли пары в эту субботу?", "расписание"),
    ("Как мне пересдать контрольную точку по SQL?", "оценки"),
    ("Не получается войти в LXP, пароль не подходит", "lxp"),
    ("Не грузится файл в задание на платформе", "lxp"),
    ("Какие документы нужны брату для поступления?", "поступление"),
    ("До какой даты можно подать документы?", "поступление"),
    ("Когда начинается приём документов?", "поступление"),
    ("Где в колледже поесть?", "другое"),
    ("Как сделать студенческий?", "другое"),
]

rnd = random.Random(7)
stream = DATA + rnd.sample(DATA, 15) + PARAPHRASES
rnd.shuffle(stream)

def run(use_cache, threshold=0.92):
    svc = Service(use_cache, threshold)
    correct = false_hits = 0
    times = []
    for text, truth in stream:
        ans, cat, src, dt = svc.handle(text)
        times.append(dt)
        correct += cat == truth
        if src in ("L1", "L2") and cat != truth:
            false_hits += 1
    st = svc.cache.stats if svc.cache else {}
    print(f"cache={use_cache} thr={threshold}: "
        f"вызовов модели {svc.model_calls}/{len(stream)}, "
        f"точность {correct/len(stream):.0%}, ложных попаданий {false_hits}, "
        f"среднее время {sum(times)/len(times):.2f} c, {st}")

run(False)
for thr in (0.85, 0.90, 0.92, 0.95):
    run(True, thr)