"""Сборка, выпуск, откат и возврат. Удаляются только запущенные здесь контейнеры."""
import json
import subprocess
from datetime import datetime, timezone
from uuid import uuid4

from pipeline.storage import ROOT, revision, write
from scripts.smoke import smoke

TAG = "dormdesk:1.1.0"


def docker(*args):
    return subprocess.check_output(["docker", *args], cwd=ROOT, text=True).strip()


def main():
    code = revision()
    server = docker("version", "--format", "{{.Server.Version}}")
    subprocess.run(["docker", "build", "--build-arg", f"CODE_REVISION={code}",
                    "-t", TAG, "."], cwd=ROOT, check=True)
    image = docker("image", "inspect", TAG, "--format", "{{.Id}}")
    result = {"server": server, "image": image, "tag": TAG, "code_revision": code,
              "timestamp": datetime.now(timezone.utc).isoformat(), "checks": []}
    for variant in ["candidate", "previous", "candidate"]:
        name = "dormdesk-check-" + uuid4().hex[:12]
        cid = docker("run", "-d", "--name", name, "--cpus=1", "--memory=512m",
                     "-p", "127.0.0.1::8000", "-e", "MODEL_VARIANT=" + variant, image)
        try:
            address = docker("port", cid, "8000/tcp").splitlines()[0]
            assert address.startswith("127.0.0.1:")
            report = smoke("http://" + address, variant, wait=90)
            assert report["version"]["code_revision"] == code
            result["checks"].append(report)
            print(variant, "OK", report["health"])
        except Exception:
            subprocess.run(["docker", "logs", "--tail", "20", cid], check=False)
            raise
        finally:
            docker("rm", "-f", cid)
    dest = ROOT / "artifacts/docker.json"
    write(dest, result)
    print("Docker smoke test OK:", dest)


if __name__ == "__main__":
    main()
