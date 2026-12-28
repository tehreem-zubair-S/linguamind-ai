"""
LinguaMind AI - Flask backend.

Routes
    GET  /               simple web text interface (Objective: text input)
    POST /               same page, shows the prediction
    POST /api/predict    JSON API  {"text": "..."}  ->  prediction
    GET  /webhook        WhatsApp webhook verification (Meta calls this once)
    POST /webhook        incoming WhatsApp messages -> model -> WhatsApp reply
    GET  /health         liveness check

The WhatsApp layer only moves text in and out. ALL language / intent decisions
come from the scikit-learn models trained in the notebook.

Environment variables (see README.md):
    VERIFY_TOKEN       any secret string you also type into Meta's webhook settings
    WHATSAPP_TOKEN     access token from the Meta app (API Setup page)
    PHONE_NUMBER_ID    "Phone number ID" of the WhatsApp business number
    APP_SECRET         (recommended) Meta app secret, used to verify X-Hub-Signature-256
    GRAPH_VERSION      Graph API version, default v23.0 (check Meta docs for the current one)
"""
import hashlib
import hmac
import logging
import os
from collections import deque

import joblib
import requests
from flask import Flask, jsonify, render_template_string, request

from text_utils import LANG_LABEL, format_reply, predict_message

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("linguamind")

app = Flask(__name__)

MODEL_DIR = os.environ.get("MODEL_DIR", "models")
def _check_sklearn_version():
    import sklearn
    path = os.path.join(MODEL_DIR, "sklearn_version.txt")
    if os.path.exists(path):
        trained = open(path).read().strip()
        if trained != sklearn.__version__:
            log.warning("Models were trained with scikit-learn %s but you have %s. "
                        "Run: pip install scikit-learn==%s", trained, sklearn.__version__, trained)


_check_sklearn_version()
language_model = joblib.load(os.path.join(MODEL_DIR, "language_model.joblib"))
intent_model = joblib.load(os.path.join(MODEL_DIR, "intent_model.joblib"))

VERIFY_TOKEN = os.environ.get("VERIFY_TOKEN", "")
WHATSAPP_TOKEN = os.environ.get("WHATSAPP_TOKEN", "")
PHONE_NUMBER_ID = os.environ.get("PHONE_NUMBER_ID", "")
APP_SECRET = os.environ.get("APP_SECRET", "")
GRAPH_VERSION = os.environ.get("GRAPH_VERSION", "v23.0")

_seen_ids = deque(maxlen=1000)  # Meta may retry a webhook; don't answer the same message twice

PAGE = """
<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>LinguaMind AI</title>
<style>
 body{font-family:system-ui,Segoe UI,Arial,sans-serif;max-width:640px;margin:40px auto;padding:0 16px;color:#1b2430}
 h1{margin-bottom:4px} .sub{color:#5b6675;margin-top:0}
 textarea{width:100%;height:96px;padding:10px;font-size:16px;border:1px solid #c5ccd6;border-radius:8px;box-sizing:border-box}
 button{margin-top:10px;padding:10px 18px;font-size:16px;border:0;border-radius:8px;background:#1f6feb;color:#fff;cursor:pointer}
 .card{margin-top:22px;padding:16px;border:1px solid #d8dee6;border-radius:10px;background:#f7f9fb}
 .row{display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid #e6ebf1} .row:last-child{border:0}
 .err{color:#b42318}
</style></head><body>
<h1>LinguaMind AI</h1>
<p class="sub">Language identification and intent classification for English, Roman Urdu and mixed messages.</p>
<form method="post">
  <textarea name="text" placeholder="e.g. bhai please notes send kar do" required>{{ text }}</textarea>
  <button type="submit">Analyse message</button>
</form>
{% if result %}
<div class="card">
 {% if result.ok %}
  <div class="row"><b>Language</b><span>{% if result.language_uncertain %}Probably {% endif %}{{ result.language_label }} ({{ '%.0f' % (result.language_confidence*100) }}%{% if result.language_uncertain %}, not sure{% endif %})</span></div>
  <div class="row"><b>Intent</b><span>{% if result.intent_uncertain %}Possibly {% endif %}{{ result.intent|capitalize }} ({{ '%.0f' % (result.intent_confidence*100) }}%{% if result.intent_uncertain %}, not sure{% endif %})</span></div>
 {% else %}<span class="err">{{ result.error }}</span>{% endif %}
</div>
{% endif %}
</body></html>
"""


def analyse(text: str) -> dict:
    return predict_message(language_model, intent_model, text)


@app.route("/", methods=["GET", "POST"])
def home():
    text, result = "", None
    if request.method == "POST":
        text = request.form.get("text", "")[:1000]
        result = analyse(text)
        if result.get("ok"):
            result["language_label"] = LANG_LABEL.get(result["language"], result["language"])
    return render_template_string(PAGE, text=text, result=result)


@app.post("/api/predict")
def api_predict():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", ""))[:1000]
    if not text.strip():
        return jsonify({"ok": False, "error": "Field 'text' is required."}), 400
    return jsonify(analyse(text))


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


# ----------------------------- WhatsApp -----------------------------------
@app.get("/webhook")
def verify_webhook():
    """Meta sends hub.mode / hub.verify_token / hub.challenge once when you save the webhook URL."""
    if request.args.get("hub.mode") == "subscribe" and VERIFY_TOKEN \
            and hmac.compare_digest(request.args.get("hub.verify_token", ""), VERIFY_TOKEN):
        return request.args.get("hub.challenge", ""), 200
    return "Verification failed", 403


def _signature_ok(raw: bytes) -> bool:
    if not APP_SECRET:  # dev mode: allow, but warn
        log.warning("APP_SECRET not set: webhook signature NOT verified (OK for local testing only)")
        return True
    sent = request.headers.get("X-Hub-Signature-256", "")
    expected = "sha256=" + hmac.new(APP_SECRET.encode(), raw, hashlib.sha256).hexdigest()
    return hmac.compare_digest(sent, expected)


def send_whatsapp_text(to: str, body: str) -> bool:
    if not (WHATSAPP_TOKEN and PHONE_NUMBER_ID):
        log.error("WHATSAPP_TOKEN / PHONE_NUMBER_ID not set: cannot send reply")
        return False
    url = f"https://graph.facebook.com/{GRAPH_VERSION}/{PHONE_NUMBER_ID}/messages"
    payload = {"messaging_product": "whatsapp", "recipient_type": "individual",
               "to": to, "type": "text", "text": {"body": body}}
    try:
        r = requests.post(url, json=payload, timeout=15,
                          headers={"Authorization": f"Bearer {WHATSAPP_TOKEN}"})
        if r.status_code >= 300:
            log.error("WhatsApp send failed %s: %s", r.status_code, r.text[:300])
            return False
        return True
    except requests.RequestException as exc:
        log.error("WhatsApp send error: %s", exc)
        return False


def extract_messages(data: dict):
    """Yield (message_id, sender_wa_id, type, text) for every message in a webhook payload."""
    for entry in data.get("entry", []):
        for change in entry.get("changes", []):
            for m in change.get("value", {}).get("messages", []) or []:
                text = m.get("text", {}).get("body", "") if m.get("type") == "text" else ""
                yield m.get("id"), m.get("from"), m.get("type"), text


@app.post("/webhook")
def incoming():
    raw = request.get_data()
    if not _signature_ok(raw):
        return "Invalid signature", 403
    data = request.get_json(silent=True) or {}
    for msg_id, sender, mtype, text in extract_messages(data):
        if msg_id in _seen_ids or not sender:
            continue
        _seen_ids.append(msg_id)
        if mtype == "text":
            reply = format_reply(analyse(text[:1000]))
        else:
            reply = "I can only analyse text messages. Please send a short English / Roman Urdu text."
        log.info("msg from ...%s type=%s", sender[-4:], mtype)  # never log full numbers / content
        send_whatsapp_text(sender, reply)
    return "OK", 200  # always 200 quickly so Meta doesn't retry; status-only webhooks also land here


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
