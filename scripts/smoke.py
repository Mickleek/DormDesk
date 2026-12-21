"""HTTP-проверка живого сервиса, нужна только стандартная библиотека."""
import argparse
import json
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, ProxyHandler, build_opener

CLIENT = build_opener(ProxyHandler({}))


def request(base, route, payload=None, expected=200):
    body = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else None
    req = Request(base + route, data=body, headers={"Content-Type": "application/json"})
    try:
        response = CLIENT.open(req, timeout=6)
    except HTTPError as exc:
        response = exc
    with response:
        result = json.load(response)
        assert response.status == expected, (route, response.status, result)
        assert response.headers["X-Request-ID"]
        if route == "/predict":
            assert response.headers["X-Request-ID"] == result["request_id"]
    return result


def smoke(base, variant, wait=45):
    deadline = time.monotonic() + wait
    while True:
        try:
            health = request(base, "/health")
            break
        except (URLError, ConnectionError, TimeoutError):
            if time.monotonic() > deadline:
                raise
            time.sleep(0.5)
    meta = request(base, "/version")
    assert health["status"] == "ok" and meta["variant"] == variant
    assert meta["version"] == health["version"]
    prediction = request(base, "/predict", {"text": "Капает кран на кухне"})
    assert prediction["category"] == "plumbing" and prediction["version"] == meta["version"]
    invalid = request(base, "/predict", {"text": "   "}, 422)
    return {"health": health, "version": meta, "predict": prediction,
            "empty_status": 422, "empty_request_id": invalid["request_id"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--variant", default="candidate", choices=["candidate", "previous"])
    args = parser.parse_args()
    print(json.dumps(smoke(args.url, args.variant), ensure_ascii=False, indent=2))
