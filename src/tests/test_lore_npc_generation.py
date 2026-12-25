import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from modes.character_lore import generate_lore_npc_cards
from modes.llm_service import ManualCancelledText


class LoreNpcResponseTests(unittest.IsolatedAsyncioTestCase):
    card = {"gender_tag": "1male", "appearance": ["short brown hair"], "default_outfit": ["blue shirt"],
            "face_tags": ["oval face"], "eye_tags": ["brown eyes"], "visual_context": "A brown-haired villager."}

    async def analyze(self, responses):
        calls = iter(responses)
        attempts = []

        async def call(task, messages, *, result_validator, **kwargs):
            attempts.append(0)
            for reply in next(calls):
                attempts[-1] += 1
                accepted, reason = result_validator(json.dumps(reply))
                if accepted:
                    break
            return SimpleNamespace(accepted=accepted, reason=reason, raw_response=reply, exception=None)

        entries = [{"source": "bot.charx", "entry_id": str(i), "title": name,
                    "content": name * 1000} for i, name in enumerate(("Mira", "Kian"))]
        with patch("modes.llm_service.callLLMTaskResult", side_effect=call):
            result = await generate_lore_npc_cards(entries, {"name": "Story"}, batch_chars=5000)
        return result, attempts

    async def test_mixed_rows_keep_valid_people_without_retrying(self):
        mira = {**self.card, "name": "Mira", "description": "항해사", "anchors": ["C001"]}
        invalid = {**self.card, "name": "Unknown", "description": "Missing evidence", "anchors": ["C099"]}
        kian = {**self.card, "name": "Kian", "description": "Scholar", "anchors": ["C002"]}
        result, attempts = await self.analyze([
            [{"candidates": [mira, invalid]}, {"unexpected": 1}],
            [{"candidates": [kian]}],
        ])
        self.assertEqual(attempts, [1, 1])
        self.assertEqual([(row["name"], row["entry_indexes"]) for row in result["candidates"]],
                         [("Mira", [0]), ("Kian", [1])])
        self.assertEqual([warning["batch"] for warning in result["warnings"]], [1])
        self.assertTrue(result["warnings"][0]["issues"])
        self.assertEqual(result["candidates"][0]["card"]["appearance"], self.card["appearance"])

    async def test_retry_when_no_card_can_be_recovered(self):
        mira = {**self.card, "name": "Mira", "description": "Navigator", "anchors": ["C001"]}
        other = {**self.card, "name": "Ren", "description": "Scholar", "anchors": ["C001"]}
        result, attempts = await self.analyze([
            [{"characters": [{**other, "appearance": []}]}, [mira, other]],
            [{"candidates": []}, {"unexpected": 1}],
        ])
        self.assertEqual(attempts, [2, 1])
        self.assertEqual([row["name"] for row in result["candidates"]], ["Mira", "Ren"])
        self.assertEqual(result["warnings"], [])

    @staticmethod
    def _entries(names, *, content=None):
        return [
            {
                "source": "bot.charx",
                "entry_id": str(i),
                "title": name,
                "content": content(name) if content is not None else name * 1000,
            }
            for i, name in enumerate(names)
        ]

    async def test_parallel_execution_preserves_batch_order(self):
        entries = self._entries(("Mira", "Kian", "Sora"))
        in_flight = 0
        peak_in_flight = 0
        batch2_done = asyncio.Event()

        async def call(task, messages, *, result_validator, execution_context, **kwargs):
            nonlocal in_flight, peak_in_flight
            batch = execution_context.metadata["batch"]
            in_flight += 1
            peak_in_flight = max(peak_in_flight, in_flight)
            try:
                if batch == 1:
                    await asyncio.wait_for(batch2_done.wait(), timeout=2)
                    reply = {"candidates": [
                        {**self.card, "name": "Mira", "description": "Navigator", "anchors": ["C001"]},
                        {**self.card, "name": "Unknown", "description": "Invalid", "anchors": ["C099"]},
                    ]}
                elif batch == 2:
                    reply = {"candidates": [
                        {**self.card, "name": "Kian", "description": "Scholar", "anchors": ["C002"]},
                        {**self.card, "name": "Ghost", "description": "Invalid", "anchors": ["C099"]},
                    ]}
                elif batch == 3:
                    reply = {"candidates": [
                        {**self.card, "name": "Sora", "description": "Guard", "anchors": ["C003"]},
                    ]}
                else:
                    raise AssertionError(f"Unexpected batch {batch}")
                accepted, reason = result_validator(json.dumps(reply))
                return SimpleNamespace(accepted=accepted, reason=reason, raw_response=reply, exception=None)
            finally:
                in_flight -= 1
                if batch == 2:
                    batch2_done.set()

        with patch("modes.llm_service.callLLMTaskResult", side_effect=call), \
             patch("modes.llm_service.routing_primary_max_concurrency", return_value=2):
            result = await asyncio.wait_for(
                generate_lore_npc_cards(entries, {"name": "Story"}, batch_chars=5000),
                timeout=2,
            )

        self.assertEqual(peak_in_flight, 2)
        self.assertEqual(result["batch_count"], 3)
        self.assertEqual(result["processed_batches"], 3)
        self.assertIs(result["cancelled"], False)
        self.assertEqual([row["name"] for row in result["candidates"]], ["Mira", "Kian", "Sora"])
        self.assertEqual([warning["batch"] for warning in result["warnings"]], [1, 2])

    async def test_concurrent_merge_preserves_tags_and_seen_previous_replaces(self):
        entries = self._entries(("Entry 0", "Entry 1"), content=lambda _name: "Mira " + "x" * 3800)

        # Concurrent overlap: neither batch sees the other's prior card.
        batch1_started = asyncio.Event()
        batch2_started = asyncio.Event()
        concurrent_previous = {}

        async def call_concurrent(task, messages, *, result_validator, execution_context, **kwargs):
            batch = execution_context.metadata["batch"]
            concurrent_previous[batch] = json.loads(messages[1]["content"])["previous_cards"]
            if batch == 1:
                batch1_started.set()
                await asyncio.wait_for(batch2_started.wait(), timeout=2)
                reply = {"candidates": [{
                    **self.card,
                    "name": "Mira",
                    "description": "Knight",
                    "anchors": ["C001"],
                    "appearance": ["long red hair", "scar on cheek"],
                    "visual_context": "A tall knight with long red hair and a crimson cloak.",
                }]}
            elif batch == 2:
                batch2_started.set()
                await asyncio.wait_for(batch1_started.wait(), timeout=2)
                reply = {"candidates": [{
                    **self.card,
                    "name": "Mira",
                    "description": "Knight",
                    "anchors": ["C002"],
                    "appearance": ["Long Red Hair", "braided ponytail"],
                    "visual_context": "A knight.",
                }]}
            else:
                raise AssertionError(f"Unexpected batch {batch}")
            accepted, reason = result_validator(json.dumps(reply))
            return SimpleNamespace(accepted=accepted, reason=reason, raw_response=reply, exception=None)

        with patch("modes.llm_service.callLLMTaskResult", side_effect=call_concurrent), \
             patch("modes.llm_service.routing_primary_max_concurrency", return_value=2):
            concurrent_result = await asyncio.wait_for(
                generate_lore_npc_cards(entries, {"name": "Story"}, batch_chars=5000),
                timeout=2,
            )

        self.assertEqual(concurrent_previous, {1: {}, 2: {}})
        merged = concurrent_result["candidates"][0]
        self.assertEqual(merged["card"]["appearance"], ["long red hair", "scar on cheek", "braided ponytail"])
        self.assertEqual(merged["card"]["visual_context"], "A tall knight with long red hair and a crimson cloak.")
        self.assertNotIn("source_batches", merged)

        # Sequential follow-up: batch 2 sees Mira in previous_cards and replaces the card.
        sequential_previous = {}

        async def call_sequential(task, messages, *, result_validator, execution_context, **kwargs):
            batch = execution_context.metadata["batch"]
            sequential_previous[batch] = json.loads(messages[1]["content"])["previous_cards"]
            if batch == 1:
                reply = {"candidates": [{
                    **self.card,
                    "name": "Mira",
                    "description": "Knight",
                    "anchors": ["C001"],
                    "appearance": ["long red hair", "scar on cheek"],
                    "visual_context": "A tall knight with long red hair and a crimson cloak.",
                }]}
            elif batch == 2:
                reply = {"candidates": [{
                    **self.card,
                    "name": "Mira",
                    "description": "Knight",
                    "anchors": ["C002"],
                    "appearance": ["short silver hair"],
                    "visual_context": "Short hair.",
                }]}
            else:
                raise AssertionError(f"Unexpected batch {batch}")
            accepted, reason = result_validator(json.dumps(reply))
            return SimpleNamespace(accepted=accepted, reason=reason, raw_response=reply, exception=None)

        with patch("modes.llm_service.callLLMTaskResult", side_effect=call_sequential), \
             patch("modes.llm_service.routing_primary_max_concurrency", return_value=1):
            sequential_result = await asyncio.wait_for(
                generate_lore_npc_cards(entries, {"name": "Story"}, batch_chars=5000),
                timeout=2,
            )

        self.assertIn("Mira", sequential_previous[2])
        replaced = sequential_result["candidates"][0]
        self.assertEqual(replaced["card"]["appearance"], ["short silver hair"])
        self.assertEqual(replaced["card"]["visual_context"], "Short hair.")
        self.assertNotIn("source_batches", replaced)

    async def test_cancellation_cancels_siblings_and_keeps_completed_batches(self):
        entries = self._entries(("Mira", "Kian", "Sora", "Taro"))

        for mode in ("manual_cancel", "task_cancel"):
            with self.subTest(mode=mode):
                started_batches = []
                cancelled_batches = set()
                batch2_started = asyncio.Event()
                batch3_started = asyncio.Event()
                batch2_ready = asyncio.Event()
                never = asyncio.Event()

                async def call(task, messages, *, result_validator, execution_context, **kwargs):
                    batch = execution_context.metadata["batch"]
                    started_batches.append(batch)
                    if batch == 1:
                        await asyncio.wait_for(batch2_started.wait(), timeout=2)
                        reply = {"candidates": [
                            {**self.card, "name": "Mira", "description": "Navigator", "anchors": ["C001"]},
                        ]}
                        accepted, reason = result_validator(json.dumps(reply))
                        return SimpleNamespace(accepted=accepted, reason=reason, raw_response=reply, exception=None)
                    if batch == 3:
                        batch3_started.set()
                        try:
                            await never.wait()
                        except asyncio.CancelledError:
                            cancelled_batches.add(3)
                            raise
                    if batch == 2:
                        batch2_started.set()
                        await asyncio.wait_for(batch3_started.wait(), timeout=2)
                        if mode == "manual_cancel":
                            return SimpleNamespace(
                                accepted=False,
                                reason="cancelled",
                                raw_response=ManualCancelledText("stop"),
                                exception=None,
                            )
                        batch2_ready.set()
                        try:
                            await never.wait()
                        except asyncio.CancelledError:
                            cancelled_batches.add(2)
                            raise
                    raise AssertionError(f"Unexpected batch {batch}")

                with patch("modes.llm_service.callLLMTaskResult", side_effect=call), \
                     patch("modes.llm_service.routing_primary_max_concurrency", return_value=2):
                    if mode == "manual_cancel":
                        result = await asyncio.wait_for(
                            generate_lore_npc_cards(entries, {"name": "Story"}, batch_chars=5000),
                            timeout=2,
                        )
                    else:
                        task = asyncio.create_task(
                            generate_lore_npc_cards(entries, {"name": "Story"}, batch_chars=5000)
                        )
                        await asyncio.wait_for(batch2_ready.wait(), timeout=2)
                        task.cancel()
                        result = await asyncio.wait_for(task, timeout=2)

                self.assertIs(result["cancelled"], True)
                self.assertEqual(result["batch_count"], 4)
                self.assertEqual(result["processed_batches"], 1)
                self.assertEqual([row["name"] for row in result["candidates"]], ["Mira"])
                self.assertNotIn(4, started_batches)
                self.assertEqual(cancelled_batches, {3} if mode == "manual_cancel" else {2, 3})
