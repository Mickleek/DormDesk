"""Одинаковые преобразования и проверка входа для API и пакетной оценки."""
import re
import unicodedata

LABELS = ("network", "plumbing", "power", "repair")
LIMIT = 300


def normalize(value: object) -> str:
    if not isinstance(value, str) or not 1 <= len(value) <= LIMIT:
        raise ValueError("Ожидается строка от 1 до 300 символов")
    if any(c in "<>" or unicodedata.category(c).startswith("C") for c in value):
        raise ValueError("Недопустимый символ")
    text = " ".join(value.lower().replace("ё", "е").split())
    if not re.search("[а-яa-z]", text):
        raise ValueError("Нужен текст заявки")
    return text


def classify(model, text: str) -> tuple[str, float]:
    probabilities = model.predict_proba([text])[0]
    best = int(probabilities.argmax())
    return str(model.classes_[best]), round(float(probabilities[best]), 6)
