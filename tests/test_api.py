from fastapi.testclient import TestClient

from stremm import IdentityEncoder, Registry, ServedModel, ServingPointer
from stremm.api import create_app


def test_serve_static_model_with_versioned_responses(sklearn_adapter, data):
    registry = Registry()
    registry.record("model_registered", {"note": "static"}, champion_version="v1")
    pointer = ServingPointer(ServedModel("v1", sklearn_adapter, IdentityEncoder()))
    client = TestClient(create_app(pointer, registry))

    x, _ = data[0]
    body = client.post("/predict", json={"x": x}).json()
    assert body["model_version"] == "v1" and body["encoder_version"] == "identity-1"
    assert body["prediction"] == sklearn_adapter.predict(x)

    status = client.get("/status").json()
    assert status["champion_version"] == "v1" and status["swaps"] == 0

    pointer.swap(ServedModel("v2", sklearn_adapter.clone(), IdentityEncoder()))
    assert client.post("/predict", json={"x": x}).json()["model_version"] == "v2"
    assert client.get("/status").json()["swaps"] == 1

    exported = client.get("/registry/export").text.strip().splitlines()
    assert len(exported) == 1
