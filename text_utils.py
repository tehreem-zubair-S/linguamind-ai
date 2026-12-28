"""
LinguaMind AI - shared text utilities.

Used by BOTH the training notebook and the Flask app, so preprocessing at
prediction time is identical to preprocessing at training time.
(The saved scikit-learn pipelines reference `preprocess` from this module, so
keep this file next to app.py and the models/ folder.)
"""
import re

import numpy as np

# Common Roman Urdu spelling variants -> one canonical form.
VARIANTS = {
    "shukria": "shukriya", "shukriyah": "shukriya", "shukria.": "shukriya",
    "mehrbani": "meherbani", "meharbani": "meherbani", "maherbani": "meherbani",
    "bohot": "bohat", "bohut": "bohat", "bahut": "bohat", "buhat": "bohat",
    "kia": "kya", "nahin": "nahi", "nai": "nahi", "nhi": "nahi",
    "plz": "please", "pls": "please", "plss": "please", "thx": "thanks", "thnx": "thanks",
    "ur": "your", "u": "you",
}

_URL = re.compile(r"https?://\S+|www\.\S+")
_NON_LETTER = re.compile(r"[^a-z\s]")
_REPEAT = re.compile(r"(.)\1{2,}")  # 3+ repeated chars -> 2


def preprocess(text: str) -> str:
    """lowercase -> drop URLs -> collapse letter elongation -> strip punctuation/digits
    -> normalise common spelling variants -> squeeze whitespace."""
    text = str(text).lower()
    text = _URL.sub(" ", text)
    text = _REPEAT.sub(r"\1\1", text)
    text = text.replace("'", "")
    text = _NON_LETTER.sub(" ", text)
    tokens = [VARIANTS.get(tok, tok) for tok in text.split()]
    return " ".join(tokens)


def _softmax(z):
    z = np.asarray(z, dtype=float)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def predict_with_confidence(pipeline, text: str):
    """Return (label, confidence 0-1). Uses predict_proba when the final model has it
    (Naive Bayes, Logistic Regression); otherwise a softmax over the SVM decision scores
    (a relative score, not a calibrated probability)."""
    clf = pipeline.steps[-1][1]
    if hasattr(clf, "predict_proba"):
        probs = pipeline.predict_proba([text])[0]
    else:
        probs = _softmax(pipeline.decision_function([text])[0])
    k = int(np.argmax(probs))
    return clf.classes_[k], float(probs[k])


def predict_message(language_model, intent_model, text: str) -> dict:
    """Run both trained models on one message."""
    text = (text or "").strip()
    if not preprocess(text):
        return {"text": text, "ok": False, "error": "Message has no readable letters."}
    lang, lang_conf = predict_with_confidence(language_model, text)
    intent, intent_conf = predict_with_confidence(intent_model, text)
    return {
        "text": text, "ok": True,
        "language": lang, "language_confidence": round(lang_conf, 3),
        "intent": intent, "intent_confidence": round(intent_conf, 3),
    }


LANG_LABEL = {"english": "English", "roman_urdu": "Roman Urdu", "mixed": "Mixed (English + Roman Urdu)"}


def format_reply(result: dict) -> str:
    """Human-readable text used for the WhatsApp reply and the web page."""
    if not result.get("ok"):
        return "Sorry, I couldn't read any text in that message. Please send a short English / Roman Urdu message."
    return (
        "LinguaMind AI result\n"
        f"Language: {LANG_LABEL.get(result['language'], result['language'])} "
        f"({result['language_confidence']:.0%})\n"
        f"Intent: {result['intent'].capitalize()} ({result['intent_confidence']:.0%})"
    )
