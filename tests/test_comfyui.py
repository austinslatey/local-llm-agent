"""ComfyUI client, workflow builder, and Image Studio API tests."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from local_agent.comfyui import (
    ComfyUIManager,
    build_workflow,
    describe_unet_pairing,
    detect_comfyui_installs,
    detect_comfyui_shared_models_dir,
    extra_model_paths_file,
    infer_family,
    load_comfyui_config,
    pick_unet_assets,
    probe_comfyui,
    reset_comfyui_manager,
    resolve_comfyui_install,
    save_comfyui_config,
    scan_comfy_assets,
    scan_disk_assets,
    write_extra_model_paths,
)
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
    "ControlNetLoader": {"input": {"required": {"control_net_name": [["canny.safetensors"], {}]}}},
    "UpscaleModelLoader": {"input": {"required": {"model_name": [["4x-UltraSharp.pth"], {}]}}},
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
    assert "canny.safetensors" in payload["controlnets"]
    assert "4x-UltraSharp.pth" in payload["upscalers"]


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
    assert workflow["12"]["class_type"] == "ImageScale"
    assert workflow["12"]["inputs"]["crop"] == "center"
    assert workflow["5"]["class_type"] == "VAEEncode"
    assert workflow["5"]["inputs"]["pixels"] == ["12", 0]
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
    assert "ComfyUI Launcher" in html
    assert 'id="comfy-install-path"' in html
    js = client.get("/static/studio.js")
    assert js.status_code == 200
    assert "/api/comfyui/generate" in js.text
    launcher = client.get("/static/comfyui.js")
    assert launcher.status_code == 200
    assert "/api/comfyui/launch" in launcher.text


def _write_model(folder: Path, name: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(b"model")
    return path


def _portable_install(root: Path) -> Path:
    (root / "python_embeded").mkdir(parents=True)
    (root / "python_embeded" / "python.exe").write_bytes(b"python")
    comfy = root / "ComfyUI"
    comfy.mkdir()
    (comfy / "main.py").write_text("print('comfy')\n", encoding="utf-8")
    models = comfy / "models"
    _write_model(models / "checkpoints", "sd_xl_base_1.0.safetensors")
    _write_model(models / "loras", "detail_tweaker.safetensors")
    _write_model(models / "vae", "ae.safetensors")
    _write_model(models / "controlnet", "canny.safetensors")
    _write_model(models / "upscale_models", "4x-UltraSharp.pth")
    _write_model(models / "diffusion_models", "flux1-dev-unet.safetensors")
    _write_model(models / "clip", "clip_l.safetensors")
    return root


def test_detect_portable_and_venv_installs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    portable = _portable_install(tmp_path / "ComfyUI_windows_portable")
    resolved = resolve_comfyui_install(portable)
    assert resolved is not None
    assert resolved["kind"] == "portable"
    assert resolved["main_py"].endswith("main.py")
    assert resolved["python"].endswith("python.exe")

    standard = tmp_path / "ComfyUI"
    (standard / "venv" / "bin").mkdir(parents=True)
    (standard / "venv" / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    (standard / "main.py").write_text("print('comfy')\n", encoding="utf-8")
    venv_install = resolve_comfyui_install(standard)
    assert venv_install is not None
    assert venv_install["kind"] == "venv"
    assert venv_install["python"].endswith("python")

    monkeypatch.setenv("COMFYUI_DIR", str(portable))
    found = detect_comfyui_installs()
    assert any(item["root"] == str(portable.resolve()) for item in found)


def test_extra_model_paths_yaml_and_disk_scan(tmp_path: Path) -> None:
    models = tmp_path / "shared-models"
    _write_model(models / "checkpoints", "flux.safetensors")
    _write_model(models / "loras", "film_grain.safetensors")
    _write_model(models / "vae", "sdxl_vae.safetensors")
    _write_model(models / "controlnet", "depth.safetensors")
    _write_model(models / "upscale_models", "4x.pth")
    _write_model(models / "unet", "wan.gguf")
    yaml_path = write_extra_model_paths(models, tmp_path / "extra_model_paths.yaml")
    text = yaml_path.read_text(encoding="utf-8")
    assert "base_path:" in text
    assert "checkpoints: checkpoints" in text
    assert "loras: loras" in text
    assert "vae: vae" in text
    assert "controlnet: controlnet" in text
    assert "upscale_models: upscale_models" in text
    assert "diffusion_models: diffusion_models" in text
    assert "clip_vision: clip_vision" in text

    scanned = scan_disk_assets(models_dir=models)
    assert "flux.safetensors" in scanned["inventory"]["checkpoints"]
    assert "film_grain.safetensors" in scanned["inventory"]["loras"]
    assert "sdxl_vae.safetensors" in scanned["inventory"]["vaes"]
    assert "depth.safetensors" in scanned["inventory"]["controlnets"]
    assert "4x.pth" in scanned["inventory"]["upscalers"]
    assert "wan.gguf" in scanned["inventory"]["diffusion_models"]
    assert scanned["folders"]["checkpoints"]["exists"] is True
    assert scanned["folders"]["text_encoders"]["hint"]


def test_comfyui_config_assets_and_launch_stop(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client.app.state.comfyui = reset_comfyui_manager()
    portable = _portable_install(tmp_path / "ComfyUI_windows_portable")
    extra = tmp_path / "extra-models"
    _write_model(extra / "checkpoints", "extra.safetensors")

    saved = client.post(
        "/api/comfyui/config",
        json={
            "comfyui_dir": str(portable),
            "comfyui_models_dir": str(extra),
            "comfyui_url": "http://127.0.0.1:8188",
        },
    )
    assert saved.status_code == 200
    config = saved.json()
    assert config["comfyui_dir"] == str(portable)
    assert config["comfyui_models_dir"] == str(extra)
    loaded = client.get("/api/comfyui/config")
    assert loaded.status_code == 200
    assert loaded.json()["comfyui_dir"] == str(portable)
    assert "detected_installs" in loaded.json()
    assert "recent_logs" in loaded.json()

    assets = client.get("/api/comfyui/assets")
    assert assets.status_code == 200
    inventory = assets.json()
    checkpoint_names = [item["name"] if isinstance(item, dict) else item for item in inventory["checkpoints"]]
    assert "sd_xl_base_1.0.safetensors" in checkpoint_names
    assert "extra.safetensors" in checkpoint_names
    assert "detail_tweaker.safetensors" in inventory["loras"]
    assert inventory["folders"]["vaes"]["count"] >= 1

    class FakeProcess:
        def __init__(self) -> None:
            self.pid = 4242
            self.stdout = iter(["Starting ComfyUI\n", "To see the GUI go to http://127.0.0.1:8188\n"])
            self._code = None

        def poll(self):
            return self._code

        def terminate(self) -> None:
            self._code = 0

        def wait(self, timeout=None):
            self._code = 0
            return 0

        def kill(self) -> None:
            self._code = 1

    launched: dict[str, object] = {}

    def fake_popen(command, **kwargs):
        launched["command"] = command
        launched["kwargs"] = kwargs
        return FakeProcess()

    reachable = {"value": False}

    def fake_reachable(url: str) -> bool:
        return reachable["value"]

    monkeypatch.setattr("local_agent.comfyui.subprocess.Popen", fake_popen)
    monkeypatch.setattr("local_agent.comfyui._url_reachable", fake_reachable)
    monkeypatch.setattr(
        "local_agent.comfyui.probe_comfyui",
        lambda url=None: {
            "ok": reachable["value"],
            "connected": reachable["value"],
            "base_url": "http://127.0.0.1:8188",
            "checkpoints": [],
            "diffusion_models": [],
            "loras": [],
            "vaes": [],
            "clips": [],
            "controlnets": [],
            "upscalers": [],
            "text_encoders": [],
        },
    )

    started = client.post("/api/comfyui/launch", json={"wait_seconds": 0})
    assert started.status_code == 200
    body = started.json()
    assert body["started"] is True
    assert body["already_running"] is False
    command = launched["command"]
    assert isinstance(command, list)
    assert "--listen" in command
    assert "--port" in command
    assert "--extra-model-paths-config" in command

    reachable["value"] = True
    again = client.post("/api/comfyui/launch", json={"wait_seconds": 0})
    assert again.status_code == 200
    assert again.json()["already_running"] is True

    stopped = client.post("/api/comfyui/stop")
    assert stopped.status_code == 200
    assert stopped.json()["stopped"] is True
    monkeypatch.undo()

    caps = client.get("/api/reels/capabilities")
    assert caps.status_code == 200
    assert "comfyui" in caps.json()
    status = client.get("/api/comfyui/status")
    assert status.status_code == 200
    assert "controlnets" in status.json()
    assert "upscalers" in status.json()


def _isolate_comfy_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Path, Path]:
    home = tmp_path / "home"
    local_app = tmp_path / "LocalAppData"
    home.mkdir()
    local_app.mkdir()
    monkeypatch.setenv("LOCALAPPDATA", str(local_app))
    monkeypatch.delenv("COMFYUI_DIR", raising=False)
    monkeypatch.setattr(Path, "home", lambda: home)
    return home, local_app


def _comfy_desktop_tree(local_app: Path, *, with_venv: bool = True) -> tuple[Path, Path]:
    install_parent = local_app / "Comfy-Desktop" / "ComfyUI-Installs" / "ComfyUI"
    comfy = install_parent / "ComfyUI"
    comfy.mkdir(parents=True)
    (comfy / "main.py").write_text("print('comfy')\n", encoding="utf-8")
    if with_venv:
        venv_python = comfy / ".venv" / "Scripts" / "python.exe"
        venv_python.parent.mkdir(parents=True)
        venv_python.write_bytes(b"python")
    standalone = install_parent / "standalone-env" / "python.exe"
    standalone.parent.mkdir(parents=True)
    standalone.write_bytes(b"python")
    _write_model(comfy / "models" / "checkpoints", "local_desktop.safetensors")
    shared = local_app / "Comfy-Desktop" / "ComfyUI-Shared" / "models"
    for folder in ("checkpoints", "diffusion_models", "loras", "vae", "upscale_models", "text_encoders"):
        (shared / folder).mkdir(parents=True, exist_ok=True)
    _write_model(shared / "checkpoints", "shared_desktop.safetensors")
    _write_model(shared / "loras", "shared_lora.safetensors")
    _write_model(shared / "diffusion_models", "shared_unet.safetensors")
    _write_model(shared / "vae", "shared_vae.safetensors")
    _write_model(shared / "upscale_models", "shared_upscale.pth")
    _write_model(shared / "text_encoders", "shared_clip.safetensors")
    return comfy, shared


def test_detect_comfy_desktop_install_and_shared_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _home, local_app = _isolate_comfy_home(monkeypatch, tmp_path)
    comfy, shared = _comfy_desktop_tree(local_app)

    found = detect_comfyui_installs()
    roots = {item["root"] for item in found}
    comfy_roots = {item["comfy_root"] for item in found}
    assert str(comfy.resolve()) in roots or str(comfy.resolve()) in comfy_roots
    match = next(item for item in found if item["comfy_root"] == str(comfy.resolve()))
    assert match["main_py"].endswith("main.py")
    assert match["python"].endswith("python.exe")
    assert ".venv" in match["python"].replace("\\", "/")

    detected_shared = detect_comfyui_shared_models_dir(comfy)
    assert detected_shared == shared.resolve()
    sibling = detect_comfyui_shared_models_dir(comfy.parent)
    assert sibling == shared.resolve()


def test_comfy_desktop_standalone_env_python_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _home, local_app = _isolate_comfy_home(monkeypatch, tmp_path)
    comfy, _shared = _comfy_desktop_tree(local_app, with_venv=False)
    resolved = resolve_comfyui_install(comfy)
    assert resolved is not None
    assert resolved["python"].replace("\\", "/").endswith("standalone-env/python.exe")
    assert resolved["kind"] == "venv"


def test_comfy_desktop_autofills_config_scan_and_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _home, local_app = _isolate_comfy_home(monkeypatch, tmp_path)
    comfy, shared = _comfy_desktop_tree(local_app)
    manager = reset_comfyui_manager()

    config = manager.config_payload()
    assert Path(config["comfyui_dir"]).resolve() in {comfy.resolve(), comfy.parent.resolve()}
    assert Path(config["comfyui_models_dir"]).resolve() == shared.resolve()
    assert load_comfyui_config().get("comfyui_dir") in {None, ""}
    assert load_comfyui_config().get("comfyui_models_dir") in {None, ""}

    scanned = scan_disk_assets()
    assert "local_desktop.safetensors" in scanned["inventory"]["checkpoints"]
    assert "shared_desktop.safetensors" in scanned["inventory"]["checkpoints"]
    assert "shared_lora.safetensors" in scanned["inventory"]["loras"]
    assert "shared_unet.safetensors" in scanned["inventory"]["diffusion_models"]
    assets = scan_comfy_assets()
    checkpoint_names = [item["name"] if isinstance(item, dict) else item for item in assets["checkpoints"]]
    assert "shared_desktop.safetensors" in checkpoint_names
    assert "shared_lora.safetensors" in assets["loras"]

    class FakeProcess:
        def __init__(self) -> None:
            self.pid = 4343
            self.stdout = iter(["Starting ComfyUI\n"])
            self._code = None

        def poll(self):
            return self._code

        def terminate(self) -> None:
            self._code = 0

        def wait(self, timeout=None):
            self._code = 0
            return 0

        def kill(self) -> None:
            self._code = 1

    launched: dict[str, object] = {}

    def fake_popen(command, **kwargs):
        launched["command"] = command
        launched["kwargs"] = kwargs
        return FakeProcess()

    monkeypatch.setattr("local_agent.comfyui.subprocess.Popen", fake_popen)
    monkeypatch.setattr("local_agent.comfyui._url_reachable", lambda url: False)
    started = manager.launch(wait_seconds=0)
    assert started["started"] is True
    command = launched["command"]
    assert isinstance(command, list)
    assert "--extra-model-paths-config" in command
    yaml_path = extra_model_paths_file()
    assert yaml_path.is_file()
    yaml_text = yaml_path.read_text(encoding="utf-8")
    assert shared.resolve().as_posix() in yaml_text.replace("\\", "/")
    saved = load_comfyui_config()
    assert Path(str(saved.get("comfyui_models_dir"))).resolve() == shared.resolve()
    manager.stop()


def test_comfy_desktop_does_not_overwrite_saved_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _home, local_app = _isolate_comfy_home(monkeypatch, tmp_path)
    _comfy_desktop_tree(local_app)
    custom_install = _portable_install(tmp_path / "custom-portable")
    custom_models = tmp_path / "custom-models"
    _write_model(custom_models / "checkpoints", "custom.safetensors")
    save_comfyui_config(comfyui_dir=str(custom_install), comfyui_models_dir=str(custom_models))

    manager = ComfyUIManager()
    config = manager.config_payload()
    assert config["comfyui_dir"] == str(custom_install)
    assert config["comfyui_models_dir"] == str(custom_models)
    scanned = scan_comfy_assets()
    checkpoint_names = [item["name"] if isinstance(item, dict) else item for item in scanned["checkpoints"]]
    assert "custom.safetensors" in checkpoint_names
    assert "shared_desktop.safetensors" not in checkpoint_names


def test_detect_posix_comfy_desktop_home_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, _local_app = _isolate_comfy_home(monkeypatch, tmp_path)
    install_parent = home / "ComfyUI-Installs" / "ComfyUI"
    comfy = install_parent / "ComfyUI"
    comfy.mkdir(parents=True)
    (comfy / "main.py").write_text("print('comfy')\n", encoding="utf-8")
    python = comfy / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\n", encoding="utf-8")
    shared = home / "ComfyUI-Shared" / "models"
    _write_model(shared / "checkpoints", "posix_shared.safetensors")

    found = detect_comfyui_installs()
    assert any(item["comfy_root"] == str(comfy.resolve()) for item in found)
    assert detect_comfyui_shared_models_dir(comfy) == shared.resolve()
    scanned = scan_disk_assets()
    assert "posix_shared.safetensors" in scanned["inventory"]["checkpoints"]


ZIMAGE_CLIPS = [
    "t5xxl_fp16.safetensors",
    "clip_l.safetensors",
    "qwen_2.5_vl_7b.safetensors",
    "qwen_3_4b.safetensors",
]
ZIMAGE_VAES = ["sdxl_vae.safetensors", "ae.safetensors"]


def test_z_image_pairs_qwen3_4b_instead_of_4096_dim_encoder() -> None:
    vae, clip, clips = pick_unet_assets(
        family="Z-Image",
        vaes=ZIMAGE_VAES,
        clips=ZIMAGE_CLIPS,
    )
    assert clip == "qwen_3_4b.safetensors"
    assert clips == ["qwen_3_4b.safetensors"]
    assert vae == "ae.safetensors"
    pairing = describe_unet_pairing(family="Z-Image", vaes=ZIMAGE_VAES, clips=ZIMAGE_CLIPS)
    assert pairing["clip_type"] == "lumina2"
    assert pairing["error"] is None


def test_z_image_missing_qwen3_encoder_is_actionable() -> None:
    with pytest.raises(ValueError, match="qwen_3_4b"):
        pick_unet_assets(
            family="Z-Image",
            vaes=ZIMAGE_VAES,
            clips=["t5xxl_fp16.safetensors", "qwen_2.5_vl_7b.safetensors"],
        )


def test_flux_and_qwen_image_pair_family_encoders() -> None:
    flux_vae, flux_clip, flux_clips = pick_unet_assets(
        family="Flux",
        vaes=ZIMAGE_VAES,
        clips=ZIMAGE_CLIPS,
    )
    assert flux_vae == "ae.safetensors"
    assert flux_clip == "clip_l.safetensors"
    assert flux_clips == ["clip_l.safetensors", "t5xxl_fp16.safetensors"]

    qwen_vae, qwen_clip, qwen_clips = pick_unet_assets(
        family="Qwen Image",
        vaes=ZIMAGE_VAES,
        clips=ZIMAGE_CLIPS,
    )
    assert qwen_vae == "ae.safetensors"
    assert qwen_clip == "qwen_2.5_vl_7b.safetensors"
    assert qwen_clips == ["qwen_2.5_vl_7b.safetensors"]


def test_build_workflow_z_image_txt2img_and_img2img() -> None:
    txt = build_workflow(
        prompt="a paper lantern over water",
        model="z_image_turbo_bf16.safetensors",
        model_type="unet",
        vae="ae.safetensors",
        clip="qwen_3_4b.safetensors",
        clips=["qwen_3_4b.safetensors"],
        quality="draft",
        aspect="9:16",
        seed=3,
    )
    assert txt["1"]["class_type"] == "UNETLoader"
    assert txt["10"]["class_type"] == "CLIPLoader"
    assert txt["10"]["inputs"]["clip_name"] == "qwen_3_4b.safetensors"
    assert txt["10"]["inputs"]["type"] == "lumina2"
    assert txt["11"]["inputs"]["vae_name"] == "ae.safetensors"
    assert txt["5"]["class_type"] == "EmptySD3LatentImage"
    assert txt["5"]["inputs"]["width"] == 768
    assert txt["5"]["inputs"]["height"] == 1344
    assert txt["13"]["class_type"] == "ModelSamplingAuraFlow"
    assert txt["6"]["inputs"]["model"] == ["13", 0]
    assert txt["6"]["inputs"]["cfg"] == 1.0
    assert txt["6"]["inputs"]["steps"] == 8

    edit = build_workflow(
        prompt="restyle this screenshot as a neon poster",
        model="z_image_turbo_bf16.safetensors",
        model_type="unet",
        source_image="shot.png",
        denoise=0.6,
        vae="ae.safetensors",
        clip="qwen_3_4b.safetensors",
        clips=["qwen_3_4b.safetensors"],
        aspect="1:1",
        seed=4,
    )
    assert edit["4"]["class_type"] == "LoadImage"
    assert edit["12"]["class_type"] == "ImageScale"
    assert edit["12"]["inputs"]["width"] == 1024
    assert edit["5"]["inputs"]["pixels"] == ["12", 0]
    assert edit["6"]["inputs"]["denoise"] == 0.6
    assert edit["10"]["inputs"]["type"] == "lumina2"


def test_pairing_endpoint_and_z_image_generate(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def assets(_url=None):
        return {
            "ok": True,
            "connected": True,
            "checkpoints": [],
            "diffusion_models": [{"name": "z_image_turbo_bf16.safetensors", "family": "Z-Image"}],
            "loras": [],
            "vaes": ZIMAGE_VAES,
            "clips": ZIMAGE_CLIPS,
            "text_encoders": ZIMAGE_CLIPS,
        }

    def online(_url=None):
        payload = assets()
        payload.update(
            {
                "base_url": "http://127.0.0.1:8188",
                "samplers": ["euler"],
                "schedulers": ["normal"],
                "error": None,
                "hint": None,
            }
        )
        return payload

    captured: dict[str, object] = {}

    def fake_run(base_url, workflow, output_dir, metadata=None, **_kwargs):
        captured["workflow"] = workflow
        captured["metadata"] = metadata or {}
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = "20261227T000000Z_0.png"
        (output_dir / filename).write_bytes(PNG_1X1)
        record = {
            "id": "20261227T000000Z_0",
            "filename": filename,
            "url": f"/api/comfyui/images/{filename}",
            "metadata": metadata or {},
        }
        (output_dir / "20261227T000000Z_0.json").write_text(json.dumps(record["metadata"]), encoding="utf-8")
        return {"prompt_id": "zimg", "images": [record], "workflow": workflow}

    monkeypatch.setattr("local_agent.web.app.probe_comfyui", online)
    monkeypatch.setattr("local_agent.web.app.scan_comfy_assets", assets)
    monkeypatch.setattr("local_agent.web.app.run_workflow", fake_run)

    pairing = client.get(
        "/api/comfyui/pairing",
        params={"model": "z_image_turbo_bf16.safetensors", "model_type": "unet"},
    )
    assert pairing.status_code == 200
    body = pairing.json()
    assert body["clip"] == "qwen_3_4b.safetensors"
    assert body["vae"] == "ae.safetensors"
    assert body["clip_type"] == "lumina2"

    generated = client.post(
        "/api/comfyui/generate",
        json={
            "prompt": "make the UI cinematic",
            "model": "z_image_turbo_bf16.safetensors",
            "model_type": "unet",
            "source_image": "shot.png",
            "denoise": 0.58,
            "aspect": "9:16",
            "seed": 21,
        },
    )
    assert generated.status_code == 200
    workflow = generated.json()["workflow"]
    assert workflow["10"]["inputs"]["clip_name"] == "qwen_3_4b.safetensors"
    assert workflow["10"]["inputs"]["type"] == "lumina2"
    assert workflow["12"]["class_type"] == "ImageScale"
    html = client.get("/").text
    assert 'id="image-companion-row"' in html
    js = client.get("/static/studio.js").text
    assert "/api/comfyui/pairing" in js

