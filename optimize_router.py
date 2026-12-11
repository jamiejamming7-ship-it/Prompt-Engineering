import random, dspy, time
from router import Router, RouterCoT
from requests_data import DATA

examples = [dspy.Example(text=t, category=c).with_inputs("text") for t, c in DATA]
random.Random(42).shuffle(examples)
trainset, devset = examples[:24], examples[24:]

def category_match(example, pred, trace=None):
    return example.category == pred.category

evaluate = dspy.Evaluate(devset=devset, metric=category_match, num_threads=1,
                         display_progress=True)

base = Router()
start = time.time()
base_score = getattr(evaluate(base), "score", None)
base_time = time.time() - start


opt = dspy.BootstrapFewShot(metric=category_match, max_bootstrapped_demos=4,
                            max_labeled_demos=4)
start = time.time()
tuned = opt.compile(Router(), trainset=trainset)
tuned_score = getattr(evaluate(tuned), "score", None)
tuned_time = time.time() - start

print(f"Router: точность {base_score}%, время {base_time:.2f} с")
print(f"BootstrapFewShot: точность {tuned_score}%, время {tuned_time:.2f} с")

tuned.save("router_tuned.json")
start = time.time()
cot = RouterCoT()
cot_score = getattr(evaluate(cot), "score", None)
cot_time = time.time() - start
print(f"RouterCoT: точность {cot_score}%, время {cot_time:.2f} с")
print(f"Вариант RouterCoT: {cot_score}")