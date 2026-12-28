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


# Below these confidences the bot says "not sure". The thresholds differ per task because the two
# deployed models score on different scales (LR probabilities vs SVM softmax scores). They were chosen
# from unseen-message cross-validation (notebook section 8b): intent < 0.40 was right ~81% of the time
# vs ~99% above it; language < 0.60 was right ~56% vs ~92%. RE-TUNE after retraining on new data.
THRESHOLDS = {"language": 0.60, "intent": 0.40}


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
        "language_uncertain": lang_conf < THRESHOLDS["language"],
        "intent_uncertain": intent_conf < THRESHOLDS["intent"],
    }


LANG_LABEL = {"english": "English", "roman_urdu": "Roman Urdu", "mixed": "Mixed (English + Roman Urdu)"}


def format_reply(result: dict) -> str:
    """Human-readable text used for the WhatsApp reply. Hedges when the model is unsure."""
    if not result.get("ok"):
        return "Sorry, I couldn't read any text in that message. Please send a short English / Roman Urdu message."
    lang_name = LANG_LABEL.get(result["language"], result["language"])
    lang_line = (f"Language: Probably {lang_name} ({result['language_confidence']:.0%}, not sure)"
                 if result["language_uncertain"] else
                 f"Language: {lang_name} ({result['language_confidence']:.0%})")
    intent_name = result["intent"].capitalize()
    intent_line = (f"Intent: Possibly {intent_name} ({result['intent_confidence']:.0%}, not sure)"
                   if result["intent_uncertain"] else
                   f"Intent: {intent_name} ({result['intent_confidence']:.0%})")
    lines = ["LinguaMind AI result", lang_line, intent_line]
    if result["language_uncertain"] or result["intent_uncertain"]:
        lines.append("I'm not fully sure about this one. A clearer or longer message helps.")
    return "\n".join(lines)
