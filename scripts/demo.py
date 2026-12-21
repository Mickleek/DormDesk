"""Живой HTTP на loopback, смена состава входов и два переключения модели."""
import json
import os
import socket
import threading
from contextlib import contextmanager
from uuid import uuid4

import uvicorn

from app.main import app
from pipeline.storage import EVAL, runtime, write
from scripts.monitor import quality, read_lines, summarize
from scripts.smoke import request, smoke


@contextmanager
def serve(variant, logfile):
    os.environ["MODEL_VARIANT"] = variant
    os.environ["DORM_LOG"] = str(logfile)
    config = uvicorn.Config(app, log_level="warning", access_log=False, lifespan="on")
    server = uvicorn.Server(config)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{port}"
        finally:
            server.should_exit = True
            thread.join(timeout=10)
            assert not thread.is_alive()


def replay(url, inputs, path):
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for case in inputs:
            reply = request(url, "/predict", {"text": case["text"]})
            out.write(json.dumps({"request_id": reply["request_id"],
                                  "label": case["expected"]}) + "\n")


def main():
    folder = runtime() / "demo" / uuid4().hex
    folder.mkdir(parents=True)
    logfile = folder / "requests.jsonl"
    cases = read_lines(EVAL)
    ordinary = [r for r in cases if r["category"] == "normal"]
    boundary = [r for r in cases if r["category"] == "boundary"]
    runs = []
    with serve("candidate", logfile) as url:
        runs.append(smoke(url, "candidate"))
        request(url, "/predict", {"text": "<script>alert(1)</script>"}, 422)
        request(url, "/predict", {"text": "а" * 2500}, 413)
        # 20 обычных обращений и затем 8 обычных + 12 неоднозначных.
        replay(url, ordinary + ordinary[:8], folder / "regular.jsonl")
        replay(url, ordinary[:8] + boundary * 3, folder / "shift.jsonl")
    before = read_lines(logfile)
    windows = {key: quality(before, read_lines(folder / (key + ".jsonl")))
               for key in ["regular", "shift"]}
    assert windows["regular"]["action"] == "ok"
    assert windows["shift"]["action"] == "investigate"
    for variant in ["previous", "candidate"]:
        with serve(variant, logfile) as url:
            runs.append(smoke(url, variant))
    assert runs[0]["version"] == runs[-1]["version"]
    assert runs[0]["version"]["model_sha256"] != runs[1]["version"]["model_sha256"]
    logs = read_lines(logfile)
    assert len(logs) == len(set(r["request_id"] for r in logs)) == 54
    report = {"http": "Uvicorn / 127.0.0.1", "smoke": runs, "summary": summarize(logs),
              "candidate_before_rollback": summarize(before), "windows": windows}
    write(folder / "service.json", report)
    write(runtime() / "demo/latest.json", {"folder": folder.name})
    print(json.dumps({"summary": report["summary"], "windows": windows}, indent=2))
    print("Results:", folder)


if __name__ == "__main__":
    main()
