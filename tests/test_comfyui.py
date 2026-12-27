"""ComfyUI client, workflow builder, and Image Studio API tests."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from local_agent.comfyui import build_workflow, infer_family, probe_comfyui
from local_agent.config import load_settings
from local_agent.web.app import create_app

PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
DATA_URL = "data:image/png;base64," + base64.b64encode(PNG_1X1).decode("ascii")

OBJECT_INFO = {
    "CheckpointLoaderSimple": {
        "input": {
            "required": {
                "ckpt_name": [
                    [
                        "sd_xl_base_1.0.safetensors",
                        "flux1-dev.safetensors",
                        "qwen_image.safetensors",
                        "z-image-turbo.safetensors",
                        "v1-5-pruned.safetensors",
                    ],
                    {},
                ]
            }
        }
    },
    "UNETLoader": {
        "input": {"required": {"unet_name": [["flux1-dev-unet.safetensors"], {}]}}
    },
    "LoraLoader": {
        "input": {
            "required": {
                "lora_name": [["detail_tweaker.safetensors", "film_grain.safetensors"], {}]
            }
        }
    },
    "KSampler": {
        "input": {
            "required": {
                "sampler_name": [["euler", "dpmpp_2m", "euler_ancestral"], {}],
                "scheduler": [["normal", "karras", "exponential"], {}],
            }
        }
    },
    "VAELoader": {"input": {"required": {"vae_name": [["ae.safetensors", "sdxl_vae.safetensors"], {}]}}},
    "CLIPLoader": {"input": {"required": {"clip_name": [["clip_l.safetensors", "t5xxl.safetensors"], {}]}}},
}


@pytest.fixture
def client(sample_workspace: Path, tmp_path: Path) -> TestClient:
    settings = load_settings(workspace=sample_workspace, runs_dir=tmp_path / "runs")
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def _install_transport(monkeypatch: pytest.MonkeyPatch, handler) -> None:
    real_client = httpx.Client

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr("local_agent.comfyui.httpx.Client", factory)


def test_infer_family_from_filenames() -> None:
    assert infer_family("sd_xl_base_1.0.safetensors") == "SDXL"
    assert infer_family("flux1-dev.safetensors") == "Flux"
    assert infer_family("qwen_image.safetensors") == "Qwen Image"
    assert infer_family("z-image-turbo.safetensors") == "Z-Image"
    assert infer_family("v1-5-pruned.safetensors") == "SD 1.5"
    assert infer_family("ponyDiffusion.safetensors") == "Pony"


def test_probe_comfyui_parses_object_info(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/system_stats":
            return httpx.Response(200, json={"system": {"os": "linux"}})
        if request.url.path == "/object_info":
            return httpx.Response(200, json=OBJECT_INFO)
        return httpx.Response(404, json={"error": "missing"})

    _install_transport(monkeypatch, handler)
    payload = probe_comfyui("http://127.0.0.1:8188")
    assert payload["ok"] is True
    assert payload["connected"] is True
    names = [item["name"] for item in payload["checkpoints"]]
    assert "sd_xl_base_1.0.safetensors" in names
    families = {item["name"]: item["family"] for item in payload["checkpoints"]}
    assert families["flux1-dev.safetensors"] == "Flux"
    assert payload["diffusion_models"][0]["name"] == "flux1-dev-unet.safetensors"
    assert "detail_tweaker.safetensors" in payload["loras"]
    assert "euler" in payload["samplers"]
    assert "karras" in payload["schedulers"]
    assert "ae.safetensors" in payload["vaes"]
    assert "clip_l.safetensors" in payload["clips"]


def test_probe_comfyui_offline_is_graceful(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request)

    _install_transport(monkeypatch, handler)
    payload = probe_comfyui("http://127.0.0.1:8188")
    assert payload["ok"] is False
    assert payload["connected"] is False
    assert payload["checkpoints"] == []
    assert "Start ComfyUI" in (payload["hint"] or "")


def test_build_workflow_txt2img_quality_and_aspect() -> None:
    workflow = build_workflow(
        prompt="a lighthouse at dusk",
        negative_prompt="blurry",
        model="sd_xl_base_1.0.safetensors",
        quality="draft",
        aspect="16:9",
        batch_size=2,
        seed=42,
    )
    assert workflow["1"]["class_type"] == "CheckpointLoaderSimple"
    assert workflow["1"]["inputs"]["ckpt_name"] == "sd_xl_base_1.0.safetensors"
    assert workflow["5"]["class_type"] == "EmptyLatentImage"
    assert workflow["5"]["inputs"]["width"] == 1344
    assert workflow["5"]["inputs"]["height"] == 768
    assert workflow["5"]["inputs"]["batch_size"] == 2
    assert workflow["6"]["inputs"]["steps"] == 12
    assert workflow["6"]["inputs"]["denoise"] == 1.0
    assert workflow["6"]["inputs"]["seed"] == 42
    assert workflow["2"]["inputs"]["text"] == "a lighthouse at dusk"
    assert workflow["3"]["inputs"]["text"] == "blurry"
    assert workflow["8"]["class_type"] == "SaveImage"

    sd15 = build_workflow(
        prompt="portrait",
        model="v1-5-pruned.safetensors",
        quality="standard",
        aspect="1:1",
        seed=1,
    )
    assert sd15["5"]["inputs"]["width"] == 512
    assert sd15["5"]["inputs"]["height"] == 512
    assert sd15["6"]["inputs"]["steps"] == 24


def test_build_workflow_image_edit_uses_load_and_denoise() -> None:
    workflow = build_workflow(
        prompt="make the sky stormy",
        model="sd_xl_base_1.0.safetensors",
        source_image="source.png",
        denoise=0.65,
        seed=7,
        batch_size=2,
    )
    assert workflow["4"]["class_type"] == "LoadImage"
    assert workflow["4"]["inputs"]["image"] == "source.png"
    assert workflow["5"]["class_type"] == "VAEEncode"
    assert workflow["5"]["inputs"]["pixels"] == ["4", 0]
    assert workflow["9"]["class_type"] == "RepeatLatentBatch"
    assert workflow["6"]["inputs"]["latent_image"] == ["9", 0]
    assert workflow["6"]["inputs"]["denoise"] == 0.65
    assert workflow["6"]["class_type"] == "KSampler"


def test_build_workflow_chains_multiple_loras() -> None:
    workflow = build_workflow(
        prompt="cinematic portrait",
        model="sd_xl_base_1.0.safetensors",
        loras=[
            {"name": "detail_tweaker.safetensors", "strength_model": 0.8, "strength_clip": 0.7},
            {"name": "film_grain.safetensors", "strength_model": 0.5, "strength_clip": 0.4},
        ],
        seed=99,
    )
    assert workflow["100"]["class_type"] == "LoraLoader"
    assert workflow["100"]["inputs"]["model"] == ["1", 0]
    assert workflow["100"]["inputs"]["clip"] == ["1", 1]
    assert workflow["100"]["inputs"]["lora_name"] == "detail_tweaker.safetensors"
    assert workflow["101"]["inputs"]["model"] == ["100", 0]
    assert workflow["101"]["inputs"]["clip"] == ["100", 1]
    assert workflow["101"]["inputs"]["lora_name"] == "film_grain.safetensors"
    assert workflow["2"]["inputs"]["clip"] == ["101", 1]
    assert workflow["3"]["inputs"]["clip"] == ["101", 1]
    assert workflow["6"]["inputs"]["model"] == ["101", 0]


def test_build_workflow_custom_json_placeholders() -> None:
    custom = {
        "3": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": "{{PROMPT}}", "clip": ["1", 1]},
        },
        "4": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": "{{NEGATIVE_PROMPT}}", "clip": ["1", 1]},
        },
        "5": {"class_type": "LoadImage", "inputs": {"image": "{{IMAGE}}"}},
        "6": {"class_type": "KSampler", "inputs": {"seed": "{{SEED}}"}},
    }
    workflow = build_workflow(
        prompt="make it neon",
        negative_prompt="low quality",
        model="ignored.safetensors",
        source_image="edit.png",
        seed=1234,
        custom_workflow_json=json.dumps(custom),
    )
    assert workflow["3"]["inputs"]["text"] == "make it neon"
    assert workflow["4"]["inputs"]["text"] == "low quality"
    assert workflow["5"]["inputs"]["image"] == "edit.png"
    assert workflow["6"]["inputs"]["seed"] == 1234


def test_status_endpoint_reports_offline_and_catalog(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def offline(_url=None):
        return {
            "ok": False,
            "connected": False,
            "base_url": "http://127.0.0.1:8188",
            "checkpoints": [],
            "diffusion_models": [],
            "loras": [],
            "samplers": ["euler"],
            "schedulers": ["normal"],
            "error": "Could not connect",
            "hint": "Start ComfyUI on http://127.0.0.1:8188 or enter your ComfyUI URL above",
        }

    monkeypatch.setattr("local_agent.web.app.probe_comfyui", offline)
    response = client.get("/api/comfyui/status")
    assert response.status_code == 200
    payload = response.json()
    assert payload["connected"] is False
    assert "Start ComfyUI" in payload["hint"]

    def online(_url=None):
        return {
            "ok": True,
            "connected": True,
            "base_url": "http://127.0.0.1:8188",
            "checkpoints": [{"name": "sd_xl_base_1.0.safetensors", "family": "SDXL"}],
            "diffusion_models": [],
            "loras": ["detail_tweaker.safetensors"],
            "samplers": ["euler", "dpmpp_2m"],
            "schedulers": ["normal", "karras"],
            "vaes": [],
            "clips": [],
            "error": None,
            "hint": None,
        }

    monkeypatch.setattr("local_agent.web.app.probe_comfyui", online)
    online_response = client.get("/api/comfyui/status", params={"url": "http://127.0.0.1:8188"})
    assert online_response.status_code == 200
    catalog = online_response.json()
    assert catalog["connected"] is True
    assert catalog["checkpoints"][0]["family"] == "SDXL"
    assert catalog["loras"] == ["detail_tweaker.safetensors"]


def test_upload_generate_history_and_image_serving(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings_images = Path(client.app.state.settings.images_dir)

    def online(_url=None):
        return {
            "ok": True,
            "connected": True,
            "base_url": "http://127.0.0.1:8188",
            "checkpoints": [{"name": "sd_xl_base_1.0.safetensors", "family": "SDXL"}],
            "diffusion_models": [],
            "loras": ["detail_tweaker.safetensors"],
            "samplers": ["euler"],
            "schedulers": ["normal"],
            "vaes": [],
            "clips": [],
            "error": None,
            "hint": None,
        }

    def fake_upload(base_url, filename, image_bytes, content_type="image/png"):
        assert image_bytes == PNG_1X1
        return {"name": filename, "subfolder": "", "type": "input", "filename": filename}

    def fake_run(base_url, workflow, output_dir, metadata=None, **_kwargs):
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = "20261227T000000Z_0.png"
        (output_dir / filename).write_bytes(PNG_1X1)
        record = {
            "id": "20261227T000000Z_0",
            "filename": filename,
            "url": f"/api/comfyui/images/{filename}",
            "metadata": metadata or {},
        }
        (output_dir / "20261227T000000Z_0.json").write_text(
            json.dumps(record["metadata"]), encoding="utf-8"
        )
        return {"prompt_id": "abc123", "images": [record], "workflow": workflow}

    monkeypatch.setattr("local_agent.web.app.probe_comfyui", online)
    monkeypatch.setattr("local_agent.web.app.upload_image", fake_upload)
    monkeypatch.setattr("local_agent.web.app.run_workflow", fake_run)

    uploaded = client.post(
        "/api/comfyui/upload",
        json={"filename": "ref.png", "data_url": DATA_URL, "comfyui_url": "http://127.0.0.1:8188"},
    )
    assert uploaded.status_code == 200
    upload_payload = uploaded.json()
    assert upload_payload["ok"] is True
    assert upload_payload["comfy_name"]
    assert upload_payload["preview_url"].startswith("/api/comfyui/images/")

    generated = client.post(
        "/api/comfyui/generate",
        json={
            "prompt": "make the sky stormy",
            "negative_prompt": "blurry",
            "model": "sd_xl_base_1.0.safetensors",
            "loras": [{"name": "detail_tweaker.safetensors", "strength_model": 0.8, "strength_clip": 0.8}],
            "source_image": upload_payload["comfy_name"],
            "quality": "standard",
            "aspect": "1:1",
            "denoise": 0.65,
            "seed": 11,
        },
    )
    assert generated.status_code == 200
    gen_payload = generated.json()
    assert gen_payload["ok"] is True
    assert gen_payload["prompt_id"] == "abc123"
    assert gen_payload["images"][0]["filename"] == "20261227T000000Z_0.png"
    assert gen_payload["workflow"]["4"]["class_type"] == "LoadImage"
    assert gen_payload["workflow"]["6"]["inputs"]["denoise"] == 0.65

    history = client.get("/api/comfyui/history")
    assert history.status_code == 200
    rows = history.json()["images"]
    assert rows
    assert rows[0]["metadata"]["prompt"] == "make the sky stormy"
    assert rows[0]["metadata"]["seed"] == 11

    image = client.get("/api/comfyui/images/20261227T000000Z_0.png")
    assert image.status_code == 200
    assert image.content == PNG_1X1
    assert settings_images.joinpath("20261227T000000Z_0.png").is_file()


@pytest.mark.parametrize(
    "bad_name",
    ["../secret.png", "..%2Fsecret.png", "foo/../../etc/passwd", "..hidden.png"],
)
def test_image_route_rejects_path_traversal(client: TestClient, bad_name: str) -> None:
    response = client.get(f"/api/comfyui/images/{bad_name}")
    assert response.status_code in {400, 404, 422}


def test_index_includes_image_studio(client: TestClient) -> None:
    html = client.get("/").text
    assert "Image Studio" in html
    assert "Describe your image or how to edit it..." in html
    js = client.get("/static/studio.js")
    assert js.status_code == 200
    assert "/api/comfyui/generate" in js.text
