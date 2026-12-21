import pytest
from fastapi.testclient import TestClient

from app.main import app
from pipeline.steps import run


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("DORM_HOME", str(tmp_path))
    monkeypatch.setenv("MODEL_VARIANT", "candidate")
    monkeypatch.setenv("DORM_LOG", str(tmp_path / "requests.jsonl"))
    return tmp_path


@pytest.fixture
def client(home):
    run("candidate")
    with TestClient(app) as c:
        yield c
