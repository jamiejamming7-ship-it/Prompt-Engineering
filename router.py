import dspy
from typing import Literal

lm = dspy.LM("ollama_chat/llama3.2:3b", temperature=0.0, cache=False)
dspy.configure(lm=lm)

FAQ = {
    "расписание": ("Расписание публикуется в LXP в разделе «Расписание». "
                   "Изменения — до 18:00 накануне."),
    "оценки": ("Баллы за КТ ставятся после защиты. "
              "Пересдача — по графику в разделе «Пересдача»."),
    "lxp": ("Проблемы со входом: сброс пароля на странице входа. "
            "Ошибки — кнопка-круг справа внизу."),
    "поступление": ("Приём документов с 20 июня по 15 августа. "
                    "Нужны паспорт, аттестат, СНИЛС, фото."),
    "другое": ("По другим вопросам обратитесь к куратору группы "
               "или в учебную часть, каб. 101."),
}

class Classify(dspy.Signature):
    """Определи категорию обращения студента в учебную часть колледжа."""
    text: str = dspy.InputField()
    category: Literal["расписание", "оценки", "lxp", 
                      "поступление", "другое"] = dspy.OutputField()

class Answer(dspy.Signature):
    """Ответь студенту вежливо, коротко и только по справке. Не выдумывай фактов."""
    question: str = dspy.InputField()
    reference: str = dspy.InputField(desc="справочная информация")
    answer: str = dspy.OutputField(desc="ответ в 1–3 предложениях")

class Router(dspy.Module):
    def __init__(self):
        super().__init__()
        self.classify = dspy.Predict(Classify)
        self.answer = dspy.Predict(Answer)

    def forward(self, text):
        cat = self.classify(text=text).category
        ref = FAQ.get(cat, FAQ["другое"])
        ans = self.answer(question=text, reference=ref).answer
        return dspy.Prediction(category=cat, answer=ans)





class RouterCoT(dspy.Module):
    """Вариант для эксперимента: ChainOfThought в классификаторе."""
    def __init__(self):
        super().__init__()
        self.classify = dspy.ChainOfThought(Classify)
        self.answer = dspy.Predict(Answer)

    def forward(self, text):
        cat = self.classify(text=text).category
        ref = FAQ.get(cat, FAQ["другое"])
        ans = self.answer(question=text, reference=ref).answer
        return dspy.Prediction(category=cat, answer=ans)
