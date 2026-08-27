from fastapi.testclient import TestClient

from api.main import app


def test_chat_completion_non_stream():
    client = TestClient(app)
    resp = client.post("/api/v1/chat/completion", json={"query": "hi", "stream": False})
    assert resp.status_code == 200
    assert "answer" in resp.json()


def test_chat_completion_stream():
    client = TestClient(app)
    resp = client.post("/api/v1/chat/completion", json={"query": "hi", "stream": True})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert "data:" in resp.text


if __name__ == "__main__":
    test_chat_completion_non_stream()
    test_chat_completion_stream()
    print("ok")
