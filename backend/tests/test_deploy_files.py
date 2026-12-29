"""Guarantees of the single-server deployment that a later edit must not break."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _compose() -> dict:
    return yaml.safe_load((ROOT / "docker-compose.prod.yml").read_text(encoding="utf-8"))


def _env_example() -> dict[str, str]:
    lines = (ROOT / ".env.production.example").read_text(encoding="utf-8").splitlines()
    return dict(line.split("=", 1) for line in lines if "=" in line and not line.startswith("#"))


def test_only_caddy_is_reachable_from_outside():
    services = _compose()["services"]
    assert set(services) == {"caddy", "backend", "qdrant", "redis"}
    assert sorted(services["caddy"]["ports"]) == ["443:443", "443:443/udp", "80:80"]
    for name in ("backend", "qdrant", "redis"):
        for port in services[name].get("ports", []):
            assert str(port).startswith("127.0.0.1:"), f"{name} publishes {port}"


def test_every_service_restarts_and_is_health_checked():
    for name, service in _compose()["services"].items():
        assert service["restart"] == "unless-stopped", name
        assert "healthcheck" in service, name


def test_data_that_must_survive_a_rebuild_is_on_named_volumes():
    compose = _compose()
    mounts = {
        (name, volume.split(":")[0], volume.split(":")[1])
        for name, service in compose["services"].items()
        for volume in service.get("volumes", [])
    }
    for mount in (
        ("qdrant", "qdrant_data", "/qdrant/storage"),
        ("redis", "redis_data", "/data"),
        ("backend", "hf_cache", "/models"),
        ("backend", "sessions", "/srv/.sessions"),
        ("caddy", "caddy_data", "/data"),
    ):
        assert mount in mounts
        assert mount[1] in compose["volumes"]


def test_the_debug_page_is_off_whatever_the_env_file_says():
    assert _compose()["services"]["backend"]["environment"]["DEBUG_UI"] == "0"


def test_example_env_names_every_setting_and_carries_no_secret():
    env = _env_example()
    for key in ("GROQ_API_KEY", "COHERE_API_KEY", "FEEDBACK_HASH_SECRET", "PUBLIC_HOST"):
        assert env[key] == "", f"{key} must be empty in the committed example"
    assert env["STT_MODEL_KEY"] == "cohere-api"
    for key in ("REDIS_URL", "QDRANT_URL", "CORS_ORIGINS"):
        assert env[key]


def test_backend_image_installs_cpu_torch_before_the_requirements():
    dockerfile = (ROOT / "backend" / "Dockerfile").read_text(encoding="utf-8")
    cpu = dockerfile.index("https://download.pytorch.org/whl/cpu")
    assert cpu < dockerfile.index("-r requirements.txt")


def test_example_env_lists_the_rate_limits_and_the_fallback_model():
    env = _env_example()
    assert env["RATE_LIMIT_ENABLED"] == "true"
    for key, value in (("CHAT_PER_MIN", "20"), ("TRANSCRIBE_PER_MIN", "6"), ("FEEDBACK_PER_MIN", "5"),
                       ("CHAT_PER_DAY", "300"), ("TRANSCRIBE_PER_DAY", "40")):
        assert env[f"RATE_LIMIT_{key}"] == value
    assert env["LLM_FALLBACK_MODEL"] == ""
