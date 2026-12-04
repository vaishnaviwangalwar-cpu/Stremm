from fastapi.testclient import TestClient

from stremm.api import create_app

from .helpers import build_stub, feed_labelled, promote_stub

KEY = {"X-Operator-Key": "s3cret"}


def client(operator_key="s3cret", with_runtime=True):
    rt, pointer, registry = build_stub(rollback_window=0)
    app = create_app(pointer, registry, rt if with_runtime else None, operator_key=operator_key)
    return TestClient(app), rt, pointer, registry


def test_controls_are_disabled_without_an_operator_key():
    c, *_ = client(operator_key=None)
    assert c.post("/control/freeze", json={"frozen": True}, headers=KEY).status_code == 403


def test_controls_reject_a_missing_or_wrong_key():
    c, rt, *_ = client()
    assert c.post("/control/freeze", json={"frozen": True}).status_code == 403
    assert c.post("/control/freeze", json={"frozen": True},
                  headers={"X-Operator-Key": "nope"}).status_code == 403
    assert not rt.frozen


def test_controls_need_a_runtime():
    c, *_ = client(with_runtime=False)
    assert c.post("/control/freeze", json={"frozen": True}, headers=KEY).status_code == 503


def test_freeze_is_applied_and_shown_in_status():
    c, rt, *_ = client()
    assert c.post("/control/freeze", json={"frozen": True}, headers=KEY).json() == {"frozen": True}
    body = c.get("/status").json()
    assert rt.frozen and body["runtime"]["frozen"] is True
    c.post("/control/freeze", json={"frozen": False}, headers=KEY)
    assert not rt.frozen


def test_rollback_endpoint_reverts_or_reports_a_conflict():
    c, rt, pointer, registry = client()
    assert c.post("/control/rollback", headers=KEY).status_code == 409  # nothing retained
    feed_labelled(rt, 30, 0)
    promote_stub(rt, pointer, candidate_label=1)
    assert c.get("/status").json()["runtime"]["retained_version"] == "v1"
    r = c.post("/control/rollback", headers=KEY)
    assert r.status_code == 200 and r.json() == {"champion_version": "v1"}
    assert pointer.current().version == "v1"
    assert any(e["payload"].get("action") == "force_rollback"
               for e in registry.events("control_action"))


def test_approve_endpoint_conflicts_when_nothing_is_pending():
    c, *_ = client()
    assert c.post("/control/approve", json={"approve": True}, headers=KEY).status_code == 409
    assert c.post("/control/approve", json={"approve": False}, headers=KEY).status_code == 409


def test_prediction_and_status_stay_open_without_a_key():
    c, *_ = client()
    assert c.get("/status").status_code == 200
    assert c.post("/predict", json={"x": [1.0, 2.0, 3.0]}).json()["model_version"] == "v1"


def test_non_ascii_operator_key_returns_403_and_invalid_predict_returns_422(sklearn_adapter):
    from stremm import IdentityEncoder, ServedModel, ServingPointer

    # Non-ASCII configured key with ASCII header used to crash hmac.compare_digest(str, str)
    c_non_ascii, rt_na, *_ = client(operator_key="caf\xe9")
    resp = c_non_ascii.post("/control/freeze", json={"frozen": True},
                            headers={"X-Operator-Key": "wrong"})
    assert resp.status_code == 403 and not rt_na.frozen

    app = create_app(ServingPointer(ServedModel("v1", sklearn_adapter, IdentityEncoder())))
    api = TestClient(app)
    assert api.post("/predict", json={"x": []}).status_code == 422
    assert api.post("/predict", json={"x": ["nan", 1.0, 2.0]}).status_code == 422
    assert api.post("/predict", json={"x": [1.0, 2.0]}).status_code == 422  # wrong feature count
