"""Preset ZIP export and import between two isolated installations, without network access."""
import asyncio
import copy
import hashlib
from io import BytesIO
import json
from pathlib import Path
import tempfile
from threading import Event
import unittest
import zipfile

import httpx
from PIL import Image

from app_paths import WORKFLOW_DIR, data_root, install_root
from comfy_installer.downloader import ResumableDownloader
from comfy_installer.manifest import load_install_manifest
from configuration import config_path
from illustration_json import workflow_json_defaults
from illustration_model_presets import selected_config
from model_preset_transfer import ModelPresetTransfer
from settings_model_preset_transfer import ModelPresetImports
from settings_resources import ResourceLibrary


WORKFLOW = "배포_공방_삽화_ANIMA_V4.json"
API_KEYS = {"other-civitai": "test-civitai-key"}


def workflow_fixture(model: str) -> dict:
    fields = {"ANIMA_DIFFUSION_MODEL": model, "ANIMA_FIRST_SAMPLER": {
        "steps": 20, "cfg": 4, "sampler_name": "euler", "scheduler": "normal", "denoise": 1,
    }, "STYLE_LORA_DATA": {"list": []}}
    return {
        "1": {"class_type": "String", "_meta": {"title": "긍정프롬프트"}, "inputs": {"value": json.dumps({"schema": "soya.illustration.v2", "fields": fields})}},
        "2": {"class_type": "SoyaModelV2", "inputs": {"prompt_json": ["1", 0], "model_key": "ANIMA_DIFFUSION_MODEL"}},
        "3": {"class_type": "SoyaSamplerV2", "inputs": {"prompt_json": ["1", 0], "sampling_key": "ANIMA_FIRST_SAMPLER"}},
    }


def safetensors(content: bytes) -> bytes:
    header = json.dumps({"weight": {"dtype": "U8", "shape": [len(content)], "data_offsets": [0, len(content)]}}).encode()
    return len(header).to_bytes(8, "little") + header + content


def image_bytes(color: str) -> bytes:
    stream = BytesIO()
    Image.new("RGB", (4, 4), color).save(stream, format="PNG")
    return stream.getvalue()


def entry(path: str, **values) -> dict:
    return {"lora_path": path, "str": 0.8, "BASE": "anima", "trigger": "", **values}


class Installation:
    """One computer: its workflow, preset store, LoRA library and import jobs."""

    def __init__(self, root: Path, respond=None):
        source = root / "src"
        source.mkdir(parents=True)
        self.library = ResourceLibrary(source)
        self.loras = self.library.root / "loras"
        self.loras.mkdir(parents=True)
        workflow = install_root(source) / WORKFLOW_DIR / WORKFLOW
        workflow.parent.mkdir(parents=True)
        model = next(Path(item["relative_path"]).name for item in load_install_manifest().models
                     if item["relative_path"].startswith("models/diffusion_models/"))
        workflow.write_text(json.dumps(workflow_fixture(model)), encoding="utf-8")
        self.workflow = str(workflow)
        self.fields = workflow_json_defaults(workflow_fixture(model))
        settings = config_path(source)
        settings.parent.mkdir(parents=True)
        self.config = {"illustration_workflow_type": "v3_anima", "chansub_workflow_type": "anima",
                       "illustration_workflow_source_paths": {"v3_anima": self.workflow, "v3": ""}}

        def unexpected(request):
            raise AssertionError(f"Unexpected request: {request.url}")

        factory = lambda: httpx.Client(transport=httpx.MockTransport(respond or unexpected), follow_redirects=True)
        self.transfer = ModelPresetTransfer(source, self.library, client_factory=factory,
                                            downloader=ResumableDownloader(client_factory=factory, max_retries=1))
        self.store = self.transfer.store("illustration")
        self.save([])

    def save(self, loras: list[dict], **fields) -> None:
        self.store.save({"version": 1, "active_id": "original", "presets": [{
            "id": "original", "name": "기본 프리셋", "config": selected_config(self.config),
            "workflows": {"v3_anima": {"path": self.workflow, "fields": {
                **copy.deepcopy(self.fields), **fields, "STYLE_LORA_DATA": {"list": loras}}}},
        }]})

    def presets(self) -> list[dict]:
        return [item for item in self.store.read()["presets"] if item["scope"] == "local"]

    def lora(self, path: str, content: bytes, *, metadata: dict | None = None, thumbnail: str = "") -> bytes:
        target = self.loras / path
        target.parent.mkdir(parents=True, exist_ok=True)
        data = safetensors(content)
        target.write_bytes(data)
        if metadata is not None:
            target.with_suffix(".metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        if thumbnail:
            target.with_suffix(".preview.png").write_bytes(image_bytes(thumbnail))
        return data

    def export(self, destination: Path, **selected) -> dict:
        """Export with the plan's defaults, changed by file name."""
        state = self.transfer.export_state("illustration", "original")
        plan = state.public()
        selections = {item["key"]: selected.get(Path(item["name"]).stem, (item["include_file"], item["include_thumbnail"]))
                      for item in plan["loras"]}
        self.transfer.write_export(state, selections, destination, lambda patch: None, Event())
        return plan


class ModelPresetTransferTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.sender = Installation(self.root / "sender")
        self.archive = self.root / "preset.zip"

    def receiver(self, respond=None) -> tuple[Installation, ModelPresetImports]:
        receiver = Installation(self.root / "receiver", respond)

        async def api_keys():
            return API_KEYS

        async def save_preset(prefix, body):
            self.assertEqual(prefix, "illustration")
            return receiver.store.change(receiver.config, body, body["workshop"])

        return receiver, ModelPresetImports(receiver.transfer, resource_lock=asyncio.Lock(),
                                            api_keys=api_keys, save_preset=save_preset)

    async def stage(self, imports: ModelPresetImports) -> dict:
        directory = imports.folder() / "upload-id"
        directory.mkdir(parents=True)
        (directory / "upload.zip").write_bytes(self.archive.read_bytes())
        staged = imports.transfer.stage_import("upload-id", "illustration", directory)
        imports._staged["upload-id"] = staged, asyncio.get_running_loop().time()
        plan = (await imports.plan("upload-id"))["plan"]
        self.assertEqual(plan["blockers"], [])
        return plan

    async def finish(self, imports: ModelPresetImports, started: dict) -> dict:
        await asyncio.wait_for(imports.job(started["job_id"]).task, 10)
        return imports.job(started["job_id"]).public()

    async def test_round_trip_keeps_every_preset_value(self):
        self.sender.lora("style/first.safetensors", b"first")
        self.sender.lora("second.safetensors", b"second")
        loras = [entry("style\\first.safetensors", str=0.35, trigger="first trigger, soft"),
                 entry("second.safetensors", str=-1.25, enabled=False)]
        artists = {"list": [{"name": "main", "BASE": "anima", "tags": "@artist one, @artist two", "enabled": True},
                            {"name": "spare", "BASE": "anima", "tags": "@artist three", "enabled": False}]}
        sampler = {**self.sender.fields["ANIMA_FIRST_SAMPLER"], "steps": 33, "cfg": 5.5, "sampler_name": "dpmpp_2m"}
        self.sender.save(loras, ANIMA_FIRST_SAMPLER=sampler, **{"workflow.artist_tags": artists})
        self.sender.export(self.archive)

        receiver, imports = self.receiver()
        plan = await self.stage(imports)
        self.assertEqual(plan["suggested_name"], "기본 프리셋 (2)")
        job = await self.finish(imports, await imports.start("upload-id", plan["suggested_name"]))

        self.assertEqual((job["status"], job["error"]), ("completed", ""))
        original, imported = self.sender.presets()[0], receiver.presets()[-1]
        self.assertEqual(imported["workflows"]["v3_anima"]["fields"], original["workflows"]["v3_anima"]["fields"])
        self.assertEqual(imported["workflows"]["v3_anima"]["path"], receiver.workflow)
        self.assertEqual(imported["config"], {
            **self.sender.store.resolved_config(original["config"]),
            "illustration_workflow_source_paths": {"v3": "", "v3_anima": receiver.workflow}})
        self.assertEqual(job["preset"], {"id": imported["id"], "name": "기본 프리셋 (2)"})
        self.assertEqual(receiver.store.read()["active_id"], imported["id"])
        self.assertEqual((receiver.loras / "style/first.safetensors").read_bytes(), safetensors(b"first"))

    def test_zip_contents_follow_links_and_selections(self):
        linked = safetensors(b"linked")
        self.sender.lora("linked.safetensors", b"linked", thumbnail="blue", metadata={
            "download_url": "https://civitai.com/api/download/models/101?token=secret", "source": "civitai",
            "version_id": 101, "sha256": hashlib.sha256(linked).hexdigest(), "file_path": str(self.sender.loras / "linked.safetensors")})
        # The sidecar describes another file, so its link would install the wrong LoRA.
        self.sender.lora("replaced.safetensors", b"replaced", metadata={
            "download_url": "https://civitai.com/api/download/models/102", "sha256": "0" * 64})
        self.sender.lora("unlinked.safetensors", b"unlinked", thumbnail="red")
        names = ["linked", "replaced", "unlinked"]
        self.sender.save([entry(f"{name}.safetensors") for name in names])

        plan = self.sender.export(self.archive)
        loras = {Path(item["name"]).stem: item for item in plan["loras"]}
        self.assertEqual([loras[name]["has_link"] for name in names], [True, False, False])
        self.assertTrue(loras["replaced"]["link_note"])
        self.assertEqual([loras[name]["include_file"] for name in names], [False, True, True])
        with zipfile.ZipFile(self.archive) as archive:
            self.assertEqual(set(archive.namelist()), {
                "manifest.json", f"loras/{loras['replaced']['key']}.safetensors", f"loras/{loras['unlinked']['key']}.safetensors",
                f"thumbnails/{loras['linked']['key']}.png", f"thumbnails/{loras['unlinked']['key']}.png"})
            text = archive.read("manifest.json").decode("utf-8")
        self.assertIn("https://civitai.com/api/download/models/101", text)
        self.assertNotIn("secret", text)
        self.assertNotIn(self.root.name, text)

        self.sender.export(self.archive, linked=(True, False), unlinked=(False, True))
        with zipfile.ZipFile(self.archive) as archive:
            self.assertEqual(set(archive.namelist()), {
                "manifest.json", f"loras/{loras['linked']['key']}.safetensors", f"loras/{loras['replaced']['key']}.safetensors",
                f"thumbnails/{loras['unlinked']['key']}.png"})
            self.assertEqual(archive.read(f"loras/{loras['linked']['key']}.safetensors"), linked)

    async def test_different_lora_with_the_same_name_is_kept(self):
        sent = self.sender.lora("style/shared.safetensors", b"sent", thumbnail="green")
        self.sender.save([entry("style/shared.safetensors", trigger="kept")])
        self.sender.export(self.archive)
        receiver, imports = self.receiver()
        existing = receiver.lora("style/shared.safetensors", b"existing")

        plan = await self.stage(imports)
        self.assertEqual([(item["action"], item["target_path"], item["renamed"]) for item in plan["loras"]],
                         [("install", "style/shared (2).safetensors", True)])
        job = await self.finish(imports, await imports.start("upload-id", "가져온 프리셋"))

        self.assertEqual(job["status"], "completed")
        self.assertEqual((receiver.loras / "style/shared.safetensors").read_bytes(), existing)
        self.assertEqual((receiver.loras / "style/shared (2).safetensors").read_bytes(), sent)
        self.assertTrue((receiver.loras / "style/shared (2).preview.png").is_file())
        self.assertEqual(receiver.presets()[-1]["workflows"]["v3_anima"]["fields"]["STYLE_LORA_DATA"]["list"],
                         [entry("style/shared (2).safetensors", trigger="kept")])

    async def test_failed_or_cancelled_lora_saves_no_preset_until_retry_succeeds(self):
        # A recorded hash makes the link trusted, so the export leaves the file out by default.
        payload = self.sender.lora("linked.safetensors", b"linked", metadata={
            "download_url": "https://civitai.com/api/download/models/101", "source": "civitai", "version_id": 101,
            "sha256": hashlib.sha256(safetensors(b"linked")).hexdigest()})
        self.sender.lora("packed.safetensors", b"packed")
        self.sender.save([entry("packed.safetensors"), entry("linked.safetensors")])
        self.sender.export(self.archive)
        behavior = {"download": "fail"}

        def respond(request):
            if request.url.path == "/api/v1/model-versions/101":
                return httpx.Response(200, json={"id": 101, "name": "v1", "model": {"name": "Linked", "type": "LORA"}, "files": [
                    {"id": 1, "name": "other-name.safetensors", "type": "Model", "sizeKB": len(payload) / 1024,
                     "hashes": {"SHA256": hashlib.sha256(payload).hexdigest()},
                     "downloadUrl": "https://civitai.com/api/download/models/101"}]})
            if request.url.path == "/api/download/models/101":
                if behavior["download"] == "fail":
                    return httpx.Response(500)
                if behavior["download"] == "cancel":
                    imports.cancel(behavior["job_id"])
                if request.headers.get("Range") == "bytes=0-0":
                    return httpx.Response(206, content=payload[:1], headers={"Content-Range": f"bytes 0-0/{len(payload)}"})
                return httpx.Response(200, content=payload)
            raise AssertionError(f"Unexpected request: {request.url}")

        receiver, imports = self.receiver(respond)
        plan = await self.stage(imports)
        self.assertEqual([item["action"] for item in plan["loras"]], ["install", "download"])
        before = receiver.presets()

        started = await imports.start("upload-id", "가져온 프리셋")
        behavior["job_id"] = started["job_id"]
        job = await self.finish(imports, started)
        self.assertEqual((job["status"], job["preset"]), ("failed", None))
        self.assertEqual([item["status"] for item in job["items"]], ["completed", "failed"])
        self.assertEqual(receiver.presets(), before)

        behavior["download"] = "cancel"
        job = await self.finish(imports, await imports.retry(started["job_id"]))
        self.assertEqual((job["status"], job["preset"]), ("cancelled", None))
        self.assertEqual(receiver.presets(), before)
        self.assertTrue((receiver.loras / "packed.safetensors").is_file())
        self.assertFalse((receiver.loras / "linked.safetensors").exists())

        behavior["download"] = "succeed"
        job = await self.finish(imports, await imports.retry(started["job_id"], "다시 시도한 프리셋"))
        self.assertEqual((job["status"], job["preset"]["name"]), ("completed", "다시 시도한 프리셋"))
        self.assertEqual((receiver.loras / "linked.safetensors").read_bytes(), payload)
        self.assertEqual(len(receiver.presets()), len(before) + 1)


if __name__ == "__main__":
    unittest.main()
