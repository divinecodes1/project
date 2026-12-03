"""VLA pilot tests: action parsing, chunk playback under the safety layers, the closed loop,
recording, and the Azure request format. All model calls are faked or mocked (no keys, no network)."""
import json
import os
import time
import unittest
from pathlib import Path
from unittest import mock

from picar_os import secrets
from picar_os.agent import AgentTools, Memory
from picar_os.brain import Brain
from picar_os.gps import Mission, Places
from picar_os.server import create_app
from picar_os.vla import ACTION_SCHEMA, ActionChunk, AzureVLA, VLAError, VLAPilot, parse_chunk

from test_azure import Base, FakeCamera, Resp   # noqa: E402
from test_picar_os import FakeHardware, FakePerception   # noqa: E402


def reply(thought="clear path", actions=((25, 0, 0.5),), pan=0, tilt=-10, progress="continue"):
    return json.dumps({"thought": thought, "progress": progress, "pan": pan, "tilt": tilt,
                       "actions": [{"speed": s, "steer": st, "seconds": t} for s, st, t in actions]})


class FakeModel:
    """Scripted VLA backend; repeats the last reply when the script runs out."""
    name, label = "azure", "Fake VLA"

    def __init__(self, replies, delay=0.0):
        self.replies, self.delay, self.calls = list(replies), delay, []

    def configured(self):
        return True

    def act(self, text, jpeg):
        self.calls.append((text, jpeg))
        time.sleep(self.delay)
        r = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(r, Exception):
            raise r
        return r


def wait_for(pred, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.02)
    return pred()


# =========================================================================
class ParseTests(unittest.TestCase):
    def test_clamps_and_caps(self):
        c = parse_chunk(reply(actions=[(90, -50, 9), (-90, 50, 1.5), (10, 0, 1.5), (10, 0, 1.5), (10, 0, 1)],
                              pan=200, tilt=-99), max_speed=30)
        self.assertEqual(c.actions[0], (30.0, -30.0, 1.5))
        self.assertEqual(c.actions[1], (-30.0, 30.0, 1.5))
        self.assertLessEqual(c.duration, 3.0 + 1e-9)          # total chunk length capped
        self.assertLessEqual(len(c.actions), 4)
        self.assertEqual((c.pan, c.tilt), (60.0, -30.0))

    def test_tolerates_fences_and_bad_fields(self):
        c = parse_chunk("```json\n" + reply(progress="weird") + "\n```", 30)
        self.assertEqual(c.progress, "continue")
        c = parse_chunk('{"thought": "x", "actions": [{"speed": "fast", "steer": null, "seconds": 0}]}', 30)
        self.assertEqual(c.actions, [(0.0, 0.0, 0.2)])

    def test_done_has_no_motion_and_empty_waits(self):
        self.assertEqual(parse_chunk(reply(progress="done", actions=[(30, 0, 1)]), 30).actions, [])
        self.assertEqual(parse_chunk(reply(actions=[]), 30).actions, [(0.0, 0.0, 0.5)])

    def test_garbage_raises(self):
        for bad in ("", "I think we should go left", "[1, 2]", "{not json}"):
            with self.assertRaises(VLAError):
                parse_chunk(bad, 30)

    def test_schema_is_strict(self):
        self.assertFalse(ACTION_SCHEMA["additionalProperties"])
        self.assertEqual(set(ACTION_SCHEMA["required"]), set(ACTION_SCHEMA["properties"]))


# =========================================================================
class PilotBase(Base):
    def setUp(self):
        super().setUp()
        os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)
        self.store.update({"azure_openai_endpoint": "https://picar.openai.azure.com/",
                           "azure_openai_deployment": "picar-brain", "vla_speed": 30})
        self.hw = FakeHardware()
        self.brain = Brain(self.hw, FakeCamera(), self.store, FakePerception())
        self.brain.tick(time.monotonic())
        self.pilot = VLAPilot(self.brain, self.brain.cam, self.brain.perception, self.store,
                              episodes_dir=Path(self.tmp.name) / "episodes")
        self.addCleanup(self.pilot.stop, "test over")

    def use(self, model):
        self.pilot.backends["azure"] = model
        self.store.update({"vla_backend": "azure"})
        return model


class ModeTests(PilotBase):
    def test_chunk_playback_then_stop(self):
        self.brain.set_mode("vla")
        mode = self.brain.modes["vla"]
        t0 = time.monotonic()
        mode.load(ActionChunk("go", [(25, -10, 0.3), (20, 15, 0.3)], pan=5, tilt=-15), t0)
        self.hw.commands.clear()
        for dt in (0.1, 0.4, 0.7):
            self.brain.tick(t0 + dt)
        self.assertEqual(self.hw.commands, [(25, -10), (20, 15), (0, 0)])
        self.assertEqual((self.brain.telemetry["pan"], self.brain.telemetry["tilt"]), (5, -15))
        self.assertTrue(self.brain.telemetry["status"].startswith("VLA: go"))

    def test_collision_guard_overrides_model(self):
        self.brain.set_mode("vla")
        t0 = time.monotonic()
        self.brain.modes["vla"].load(ActionChunk("ram it", [(30, 0, 1.0)]), t0)
        self.hw.dist = 12
        self.brain.tick(t0 + 0.1)
        self.assertEqual(self.hw.commands[-1][0], 0)
        self.assertEqual(self.brain.intervention["layer"], "collision")

    def test_replacing_chunk(self):
        self.brain.set_mode("vla")
        mode, t0 = self.brain.modes["vla"], time.monotonic()
        mode.load(ActionChunk("a", [(20, 0, 1.0)]), t0)
        mode.load(ActionChunk("b", [(-20, 30, 0.5)]), t0 + 0.2)
        self.assertEqual(mode.current(t0 + 0.3), (-20, 30))
        self.assertAlmostEqual(mode.remaining(t0 + 0.3), 0.4, places=5)


class PilotTests(PilotBase):
    def test_runs_to_done_and_records(self):
        model = self.use(FakeModel([reply("door ahead", [(25, 0, 0.2)]),
                                    reply("at the door", progress="done")]))
        msg = self.pilot.start("drive to the door")
        self.assertIn("drive to the door", msg)
        self.assertEqual(self.brain.mode.name, "vla")
        self.assertTrue(wait_for(lambda: self.pilot.state == "done"))
        self.assertEqual(self.brain.mode.name, "manual")
        self.assertEqual(self.pilot.result, "at the door")
        text, jpeg = model.calls[0]
        self.assertIn("Goal: drive to the door", text)
        self.assertEqual(jpeg, b"jpeg")
        self.assertIn("door ahead", model.calls[1][0])         # history fed back to the model
        ep = next((Path(self.tmp.name) / "episodes").iterdir())
        rows = [json.loads(line) for line in (ep / "steps.jsonl").read_text().splitlines()]
        self.assertEqual([r["action"]["progress"] for r in rows], ["continue", "done"])
        self.assertEqual((ep / rows[0]["frame"]).read_bytes(), b"jpeg")
        self.assertEqual(json.loads((ep / "episode.json").read_text())["result"], "done")

    def test_estop_interrupts(self):
        self.use(FakeModel([reply(actions=[(25, 0, 1.5), (25, 0, 1.5)])]))
        self.pilot.start("explore")
        self.assertTrue(wait_for(lambda: self.pilot.steps))
        self.brain.set_estop(True)
        self.assertTrue(wait_for(lambda: self.pilot.state == "stopped"))
        self.assertIn("interrupted", self.pilot.result)

    def test_overrides_are_reported_to_model(self):
        model = self.use(FakeModel([reply(actions=[(30, 0, 0.3)])]))
        self.pilot.latency = 0.0
        self.pilot.start("go forward")
        self.assertTrue(wait_for(lambda: self.pilot.steps))     # first chunk loaded and driving
        self.hw.dist = 10
        self.brain.tick(time.monotonic())                      # collision guard intervenes
        self.assertTrue(wait_for(lambda: any("Safety system interventions" in t for t, _ in model.calls)))

    def test_model_errors_give_up(self):
        self.use(FakeModel([VLAError("HTTP 500")]))
        with mock.patch("picar_os.vla.threading.Event.wait", return_value=False):
            self.pilot.start("go")
            self.assertTrue(wait_for(lambda: self.pilot.state == "failed"))
        self.assertIn("unavailable", self.pilot.result)
        self.assertEqual(self.brain.mode.name, "manual")

    def test_impossible_and_new_goal(self):
        self.use(FakeModel([reply("a wall blocks the way", progress="impossible")]))
        self.pilot.start("drive through the wall")
        self.assertTrue(wait_for(lambda: self.pilot.state == "failed"))
        self.assertIn("wall", self.pilot.result)
        self.use(FakeModel([reply(actions=[(20, 0, 1.5)], thought="second goal")]))
        self.pilot.start("goal one")
        self.pilot.start("goal two")                            # replaces the running goal
        self.assertTrue(wait_for(lambda: self.pilot.steps and self.pilot.steps[-1].chunk.thought == "second goal"))
        self.assertEqual(self.pilot.instruction, "goal two")
        self.assertEqual(self.pilot.state, "running")

    def test_refuses_without_model_or_instruction(self):
        self.store.update({"vla_backend": "claude"})            # no Anthropic key in tests
        with self.assertRaises(RuntimeError):
            self.pilot.start("go")
        self.use(FakeModel([reply()]))
        with self.assertRaises(ValueError):
            self.pilot.start("   ")
        self.assertEqual(self.brain.mode.name, "manual")


# =========================================================================
class AzureVLATests(PilotBase):
    def test_request_format_and_fallbacks(self):
        az = AzureVLA(self.store)
        self.assertTrue(az.configured())                         # uses the Azure AI services key
        ok = Resp(payload={"choices": [{"message": {"content": reply()}, "finish_reason": "stop"}]})
        bad_fmt = Resp(400, text='{"error": {"message": "response_format json_schema not supported"}}')
        with mock.patch.object(az.session, "post", side_effect=[bad_fmt, ok]) as post:
            self.assertEqual(az.act("Goal: x", b"\xff\xd8jpeg"), reply())
        first = post.call_args_list[0]
        self.assertEqual(first.args[0], "https://picar.openai.azure.com/openai/v1/chat/completions")
        body = first.kwargs["json"]
        self.assertEqual(body["model"], "picar-brain")
        self.assertEqual(body["response_format"]["type"], "json_schema")
        self.assertEqual(body["reasoning_effort"], "none")
        img = body["messages"][1]["content"][1]["image_url"]
        self.assertTrue(img["url"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(post.call_args_list[1].kwargs["json"]["response_format"], {"type": "json_object"})
        with mock.patch.object(az.session, "post", return_value=Resp(429, text="{}")):
            with self.assertRaises(VLAError):
                az.act("x", None)


class ApiAndAgentTests(PilotBase):
    def test_api(self):
        self.use(FakeModel([reply(actions=[(20, 0, 1.5)])]))
        c = create_app(self.brain, vla=self.pilot).test_client()
        self.assertEqual(c.post("/api/vla", json={"action": "start", "instruction": ""}).status_code, 400)
        r = c.post("/api/vla", json={"action": "start", "instruction": "find the chair"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["state"], "running")
        self.assertEqual(c.get("/api/state").get_json()["vla"]["instruction"], "find the chair")
        self.assertEqual(c.post("/api/vla", json={"action": "stop"}).get_json()["state"], "stopped")
        self.brain.set_estop(True)
        self.assertEqual(c.post("/api/vla", json={"action": "start", "instruction": "go"}).status_code, 409)

    def test_agent_tool(self):
        self.use(FakeModel([reply(actions=[(20, 0, 1.5)], thought="I see a chair")]))
        tools = AgentTools(self.brain, self.brain.cam, FakePerception(), None, Places(Path(self.tmp.name) / "p.json"),
                           Mission(), mock.Mock(), self.store, Memory(Path(self.tmp.name) / "m.json"), vla=self.pilot)
        out, err = tools.run("vla_drive", {"action": "start", "instruction": "go to the chair"})
        self.assertFalse(err)
        self.assertTrue(wait_for(lambda: self.pilot.steps))
        st, err = tools.run("vla_drive", {"action": "status"})
        self.assertIn("I see a chair", st)
        tools.run("stop", {})                                     # the generic stop also ends the pilot
        self.assertTrue(wait_for(lambda: self.pilot.state == "stopped"))


if __name__ == "__main__":
    unittest.main()
