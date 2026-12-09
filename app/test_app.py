from app import app


def test_home_page_loads():
    client = app.test_client()
    response = client.get("/")
    assert response.status_code == 200


def test_spam_message_is_detected():
    client = app.test_client()
    response = client.post("/api/predict", json={"message": "WINNER! You won a free iPhone, call now to claim your prize"})
    assert response.status_code == 200
    assert response.get_json()["label"] == "Spam"