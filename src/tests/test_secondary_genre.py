"""Bot-owned secondary settings survive saving and activate only in secondary output modes."""
from copy import deepcopy
import importlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from modes import illustration_context_pipeline as pipeline
from modes import illustration_prompt_builders as builders
from modes import illustration_simple_pipeline as simple_pipeline
from modes.illust_prompt_builder import IllustPromptBuilder
from modes.illustration_prompt_structure import build_prompt_structure

bot_module = importlib.import_module("modes.bot_mode")
PROMPTS = Path(__file__).resolve().parents[1] / "prompts" / "lighbd"


class SecondarySettingsPersistenceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.data = {"bots": [
            {"name": name, "preset_scope": "local", "system_prompt_preset": "Shared"}
            for name in ("First", "Second")
        ], "system_prompt_presets": {"Shared": "Custom setting"}}
        for name, options in (
            ("_load_bot_data", {"side_effect": lambda: deepcopy(self.data)}),
            ("_load_bot_data_readonly", {"side_effect": lambda: deepcopy(self.data)}),
            ("_save_bot_data", {"side_effect": self.save}),
            ("_load_builtin_presets", {"return_value": {"Builtin": "Shipped setting"}}),
        ):
            patcher = patch.object(bot_module, name, **options)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.manager = bot_module.BotMode()

    def save(self, value):
        self.data = deepcopy(value)

    async def write_secondary(self, bot_name="First", **overrides):
        return await self.manager.handle_save_secondary_settings(SimpleNamespace(json=AsyncMock(return_value={
            "bot_name": bot_name,
            "bot_type": "secondary",
            "secondary_mode": "single",
            "secondary_work_title": "  Example Work: Part II  ",
            **overrides,
        })))

    async def read_secondary(self, bot_name="First"):
        response = await self.manager.handle_get_secondary_settings(SimpleNamespace(query={"bot_name": bot_name}))
        self.assertEqual(response.status, 200, response.text)
        return json.loads(response.text)

    async def test_saved_secondary_settings_are_owned_by_bot(self):
        response = await self.write_secondary()
        self.assertEqual(response.status, 200, response.text)
        first, second = await self.read_secondary("First"), await self.read_secondary("Second")
        self.assertEqual(
            (first["bot_type"], first["secondary_mode"], first["secondary_work_title"]),
            ("secondary", "single", "Example Work: Part II"),
        )
        self.assertEqual(
            (second["bot_type"], second["secondary_mode"], second["secondary_work_title"]),
            ("original", "single", ""),
        )
        self.assertEqual(self.data["system_prompt_presets"]["Shared"], "Custom setting")

    async def test_mode_switch_preserves_secondary_work_title(self):
        await self.write_secondary()
        response = await self.manager.handle_save_secondary_settings(SimpleNamespace(json=AsyncMock(return_value={
            "bot_name": "First",
            "bot_type": "original",
        })))
        self.assertEqual(response.status, 200, response.text)
        saved = await self.read_secondary("First")
        self.assertEqual(saved["bot_type"], "original")
        self.assertEqual(saved["secondary_work_title"], "Example Work: Part II")

    async def test_legacy_secondary_genre_migrates_non_destructively_on_read(self):
        self.data["bots"][0]["genre"] = "secondary_bot"
        self.data["bots"][0]["genre_work_title"] = "Legacy Work"
        resolved = await self.read_secondary("First")
        self.assertEqual(
            (resolved["bot_type"], resolved["secondary_mode"], resolved["secondary_work_title"]),
            ("secondary", "single", "Legacy Work"),
        )
        sp_resp = await self.manager.handle_get_system_prompt(SimpleNamespace(query={"bot_name": "First"}))
        sp = json.loads(sp_resp.text)
        self.assertEqual(sp["genre"], "")

    async def test_system_prompt_rejects_legacy_secondary_genre_values(self):
        before = deepcopy(self.data)
        for legacy in ("secondary_bot", "secondary_bot_crossover"):
            response = await self.manager.handle_save_system_prompt(SimpleNamespace(json=AsyncMock(return_value={
                "bot_name": "First", "preset_name": "Shared", "scope": "local",
                "text": "Custom setting", "genre": legacy,
            })))
            self.assertEqual(response.status, 400, response.text)
        self.assertEqual(self.data, before)


class SecondaryOutputModePromptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prompts = {key: (PROMPTS / filename).read_text(encoding="utf-8")
                       if (PROMPTS / filename).is_file() else ""
                       for key, filename in pipeline.PROMPT_FILES.items()}

    def toggles(self, **overrides):
        return pipeline.merged_toggles({
            "bot_type": "secondary",
            "secondary_mode": "single",
            "secondary_work_title": "Example Work: Part II",
            **overrides,
        }, for_generation=True)

    def test_secondary_simple_modes_include_work_setting_and_ordinary_modes_exclude_it(self):
        for model, mode in (
            ("anima", "illustration_secondary_simple"),
            ("moss", "illustration_secondary_simple"),
            ("moss", "manga_secondary_simple"),
        ):
            with self.subTest(secondary=True, model=model, mode=mode):
                toggles = self.toggles(illustration_model_family=model, illustration_output_mode=mode)
                structure = build_prompt_structure(self.prompts, toggles=toggles)
                detail = next(stage for stage in structure["stages"] if stage["key"] == "detail")
                self.assertIn("EXISTING WORK SETTING", detail["messages"][0]["content"])
                self.assertIn("{2차봇 작품명}", detail["messages"][0]["content"])
                self.assertTrue(any(part["path"].endswith("genre_secondary.txt")
                                    for part in detail["system_parts"]))

                messages, _, _ = simple_pipeline.build_simple_cut_batch_messages(
                    prompts=self.prompts,
                    toggles=toggles,
                    cuts=[{"cut_index": 0, "slot": 0, "anchor_segment": "C001", "chars": [], "moment": "test"}],
                    resolved_chars_by_cut={0: []},
                    new_npc_candidates=[],
                    prior_outfit_state={},
                    visual_profiles={},
                    registered_names=[],
                    canvas_sizes={"solo": (1024, 1024), "group": (1152, 768)},
                )
                self.assertIn("Example Work: Part II", messages[0]["content"])
                self.assertIn("EXISTING WORK SETTING", messages[0]["content"])
                self.assertIn("SECONDARY WORK CHARACTER TAG RULES", messages[0]["content"])

        for model, mode in (
            ("anima", "illustration"),
            ("anima", "illustration_simple"),
            ("moss", "illustration"),
            ("moss", "illustration_simple"),
            ("moss", "manga"),
            ("moss", "manga_simple"),
        ):
            with self.subTest(secondary=False, model=model, mode=mode):
                toggles = self.toggles(illustration_model_family=model, illustration_output_mode=mode)
                structure = build_prompt_structure(self.prompts, toggles=toggles)
                self.assertNotIn("EXISTING WORK SETTING", json.dumps(structure, ensure_ascii=False))
                self.assertNotIn("Example Work: Part II", json.dumps(structure, ensure_ascii=False))

    def test_crossover_secondary_mode_uses_crossover_prompt_only_in_secondary_output_mode(self):
        toggles = self.toggles(
            illustration_model_family="moss",
            illustration_output_mode="illustration_secondary_simple",
            secondary_mode="crossover",
            secondary_work_title="",
            secondary_crossover_works="Work A, Work B",
            secondary_crossover_background="Modern fantasy",
        )
        structure = build_prompt_structure(self.prompts, toggles=toggles)
        detail = next(stage for stage in structure["stages"] if stage["key"] == "detail")
        self.assertIn("Setting mode: crossover of existing fictional works", detail["messages"][0]["content"])
        self.assertIn("{크로스오버 주요 등장 작품}", detail["messages"][0]["content"])
        self.assertTrue(any(part["path"].endswith("genre_secondary_crossover.txt")
                            for part in detail["system_parts"]))


class PromptBuilderNameTagTests(unittest.TestCase):
    def test_disabled_name_tag_never_inserts_card_storage_name(self):
        raw = "[NAME]\nClara\n[SETUP]\nsimple background\n[CHAR]\n1girl, long hair"
        characters = [{"name": "Clara", "use_image_name_tag": False, "image_name_tag": "clara (example)"}]
        sections = IllustPromptBuilder.parse_sections(raw, lb_extra=[], characters=characters)
        self.assertEqual(sections["char"], "1girl, long hair")

        bound = IllustPromptBuilder.apply_bound_character_identity_tags(
            "1girl, long hair", ["Clara"], characters,
        )
        self.assertEqual(bound, "1girl, long hair")

    def test_enabled_empty_name_tag_does_not_insert_card_storage_name(self):
        raw = "[NAME]\nClara\n[CHAR]\n1girl, long hair"
        characters = [{"name": "Clara", "use_image_name_tag": True, "image_name_tag": "   "}]
        sections = IllustPromptBuilder.parse_sections(raw, lb_extra=[], characters=characters)
        self.assertEqual(sections["char"], "1girl, long hair")

    def test_enabled_name_tag_inserts_danbooru_tag_alongside_appearance(self):
        raw = "[NAME]\nClara\n[CHAR]\n1girl, long hair, blue eyes"
        characters = [{"name": "Clara", "use_image_name_tag": True, "image_name_tag": r"clara \(example\)"}]
        sections = IllustPromptBuilder.parse_sections(raw, lb_extra=[], characters=characters)
        self.assertEqual(sections["char"], r"clara \(example\), 1girl, long hair, blue eyes")


if __name__ == "__main__":
    unittest.main()
