"""Offline tests for app.py (no internet / no Meta account needed). Run:  python test_app.py"""
import hashlib, hmac, json, os
from unittest import mock

os.environ.update(VERIFY_TOKEN="vt123", WHATSAPP_TOKEN="tok", PHONE_NUMBER_ID="111", APP_SECRET="sec")
import app as A

c = A.app.test_client()

def wa_payload(msg_id, text=None, mtype="text"):
    m = {"id": msg_id, "from": "923001234567", "type": mtype}
    if mtype == "text": m["text"] = {"body": text}
    return {"object": "whatsapp_business_account",
            "entry": [{"changes": [{"field": "messages", "value": {"messages": [m]}}]}]}

def post(payload, secret="sec"):
    raw = json.dumps(payload).encode()
    sig = "sha256=" + hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest()
    return c.post("/webhook", data=raw, headers={"X-Hub-Signature-256": sig, "Content-Type": "application/json"})

# 1 web pages / API
assert c.get("/health").json["status"] == "ok"
r = c.post("/", data={"text": "bhai please notes send kar do"}); assert b"Intent" in r.data and r.status_code == 200
r = c.post("/api/predict", json={"text": "thank you so much"}); assert r.json["intent"] == "thanks", r.json
assert c.post("/api/predict", json={}).status_code == 400
assert c.post("/api/predict", json={"text": "!!! 123"}).json["ok"] is False

# 2 webhook verification
assert c.get("/webhook?hub.mode=subscribe&hub.verify_token=vt123&hub.challenge=999").data == b"999"
assert c.get("/webhook?hub.mode=subscribe&hub.verify_token=WRONG&hub.challenge=999").status_code == 403

# 3 signature enforcement
assert post(wa_payload("m0", "hi"), secret="badsecret").status_code == 403

# 4 incoming text -> reply sent; duplicate ignored; non-text handled; status-only payload ok
with mock.patch.object(A.requests, "post") as rp:
    rp.return_value.status_code = 200
    assert post(wa_payload("m1", "thanks a lot for your help")).status_code == 200
    assert rp.call_count == 1
    body = rp.call_args.kwargs["json"]
    assert body["to"] == "923001234567" and "Intent: Thanks" in body["text"]["body"], body
    assert "/v23.0/111/messages" in rp.call_args.args[0]
    post(wa_payload("m1", "thanks a lot for your help")); assert rp.call_count == 1  # duplicate
    post(wa_payload("m2", mtype="image")); assert rp.call_count == 2
    assert "only analyse text" in rp.call_args.kwargs["json"]["text"]["body"]
    status_only = {"entry": [{"changes": [{"value": {"statuses": [{"id": "x", "status": "read"}]}}]}]}
    assert post(status_only).status_code == 200 and rp.call_count == 2
# 5 low-confidence hedging
r = c.post("/api/predict", json={"text": "ok"}).json
assert r["intent_uncertain"] is True, r
assert c.post("/api/predict", json={"text": "thank you so much for the notes"}).json["intent_uncertain"] is False
with mock.patch.object(A.requests, "post") as rp:
    rp.return_value.status_code = 200
    post(wa_payload("m9", "ok"))
    assert "not fully sure" in rp.call_args.kwargs["json"]["text"]["body"]
    post(wa_payload("m10", "thank you so much for the notes"))
    assert "not fully sure" not in rp.call_args.kwargs["json"]["text"]["body"]
print("All app tests passed")
