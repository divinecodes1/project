"""Azure OpenAI Driver agent - HTTP mocked in the v1 Chat Completions format."""
import json
import time
import unittest
from pathlib import Path
from unittest import mock

from picar_os import secrets
from picar_os.agent import SYSTEM_PROMPT, TOOLS, AgentHub, AgentTools, Memory
from picar_os.azure_brain import AzureBrainAgent, AzureBrainError, to_openai_tools
from picar_os.brain import Brain
from picar_os.gps import Mission, Places

from test_azure import Base, FakeCamera, Resp   # noqa: E402
from test_picar_os import FakeHardware, FakePerception   # noqa: E402


def completion(content=None, calls=None, finish="stop"):
    msg = {"role": "assistant", "content": content}
    if calls:
        msg["tool_calls"] = [{"id": f"call_{i}", "type": "function",
                              "function": {"name": n, "arguments": a}} for i, (n, a) in enumerate(calls)]
        finish = "tool_calls"
    return Resp(payload={"choices": [{"message": msg, "finish_reason": finish}], "usage": {}})


class AzureBrainTests(Base):
    def setUp(self):
        super().setUp()
        self.store.update({"azure_openai_endpoint": "https://picar.openai.azure.com/",
                           "azure_openai_deployment": "picar-brain"})
        self.brain = Brain(FakeHardware(), FakeCamera(), self.store, FakePerception())
        self.brain.tick(time.monotonic())
        self.tools = AgentTools(self.brain, self.brain.cam, FakePerception(), None, Places(Path(self.tmp.name) / "p.json"),
                                Mission(), mock.Mock(), self.store, Memory(Path(self.tmp.name) / "m.json"))
        self.agent = AzureBrainAgent(self.tools, self.store, self.tools.memory, SYSTEM_PROMPT, TOOLS)

    def test_tool_schema_conversion(self):
        t = to_openai_tools(TOOLS)
        self.assertEqual(t[0]["type"], "function")
        names = {x["function"]["name"] for x in t}
        self.assertTrue({"drive", "look", "set_autopilot", "route_to", "scout", "charging"} <= names)

    def test_tool_loop_and_request_shape(self):
        replies = [completion(calls=[("set_autopilot", '{"mode": "explore"}')]),
                   completion("Exploring now. I'll steer around obstacles.")]
        with mock.patch.object(self.agent.session, "post", side_effect=replies) as post:
            texts, tools = [], []
            final = self.agent.respond("explore please", texts.append, lambda *a: tools.append(a[0]))
        self.assertEqual(final, "Exploring now. I'll steer around obstacles.")
        self.assertEqual(tools, ["set_autopilot"])
        self.assertEqual(self.brain.mode.name, "avoid")
        url, kw = post.call_args_list[0][0][0], post.call_args_list[0][1]
        self.assertEqual(url, "https://picar.openai.azure.com/openai/v1/chat/completions")
        self.assertEqual(kw["headers"]["api-key"], "k" * 32)          # reuses the AI services key
        self.assertEqual(kw["json"]["model"], "picar-brain")
        self.assertEqual(kw["json"]["reasoning_effort"], "none")
        second = post.call_args_list[1][1]["json"]["messages"]
        self.assertEqual(second[0]["role"], "system")
        tool_msg = next(m for m in second if m["role"] == "tool")
        self.assertEqual(tool_msg["tool_call_id"], "call_0")

    def test_look_sends_image_after_tool_results(self):
        self.brain.cam.jpeg_for_ai = lambda *a, **k: b"\xff\xd8jpeg"
        replies = [completion(calls=[("look", "{}")]), completion("I see the floor.")]
        with mock.patch.object(self.agent.session, "post", side_effect=replies) as post:
            self.agent.respond("what do you see", lambda t: None, lambda *a: None)
        msgs = post.call_args_list[1][1]["json"]["messages"]
        roles = [m["role"] for m in msgs]
        self.assertEqual(roles[-2:], ["tool", "user"])
        self.assertTrue(msgs[-1]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

    def test_bad_arguments_are_reported_not_run(self):
        replies = [completion(calls=[("drive", "not json")]), completion("Sorry, let me retry.")]
        with mock.patch.object(self.agent.session, "post", side_effect=replies) as post:
            self.agent.respond("go", lambda t: None, lambda *a: None)
        tool_msg = next(m for m in post.call_args_list[1][1]["json"]["messages"] if m["role"] == "tool")
        self.assertIn("ERROR: Invalid arguments", tool_msg["content"])

    def test_retries_without_reasoning_effort(self):
        replies = [Resp(400, {"error": {"message": "Unsupported parameter: 'reasoning_effort'"}}), completion("Hi!")]
        with mock.patch.object(self.agent.session, "post", side_effect=replies) as post:
            self.assertEqual(self.agent.respond("hi", lambda t: None, lambda *a: None), "Hi!")
        self.assertNotIn("reasoning_effort", post.call_args_list[1][1]["json"])

    def test_errors(self):
        with mock.patch.object(self.agent.session, "post", return_value=Resp(401, {"error": {"message": "bad"}})):
            with self.assertRaises(AzureBrainError) as cm:
                self.agent.respond("hi", lambda t: None, lambda *a: None)
        self.assertIn("rejected", str(cm.exception))

    def test_duplicate_voice_and_quiet(self):
        # live test 2026-11-11: phone mic and car mic both heard "Hello PiCar"
        speech = mock.Mock(busy=False)
        hub = AgentHub(self.tools, speech, self.store)
        first = hub.submit("hello paigar", "voice-phone")
        self.assertEqual(hub.submit("Hello Paikar", "voice"), first)          # duplicate ignored
        self.assertEqual(hub.q.qsize(), 1)
        hub.submit("what is the time", "chat")                                  # typed: never deduped
        self.assertEqual(hub.q.qsize(), 2)
        self.brain.set_mode("avoid")
        hub.submit("please stop don't speak", "voice-phone")
        speech.interrupt.assert_called_once()
        self.assertEqual(self.brain.mode.name, "manual")                       # "stop" also stops the car
        self.assertEqual(hub.q.qsize(), 2)                                      # not sent to the AI
        hub.submit("be quiet", "chat")
        self.assertEqual(speech.interrupt.call_count, 2)

    def test_hub_routing(self):
        hub = AgentHub(self.tools, mock.Mock(busy=False), self.store)
        self.assertEqual(hub.backend(), "azure")                    # auto: no Claude key, Azure configured
        self.assertIn("picar-brain", hub.status()["model"])
        self.store.update({"ai_brain": "offline"})
        self.assertEqual(hub.backend(), "offline")
        self.store.update({"ai_brain": "claude"})
        self.assertEqual(hub.backend(), "offline")                  # no Claude key -> offline
        secrets.set_many({"anthropic_api_key": "sk-ant-" + "x" * 40})
        self.store.update({"ai_brain": "auto"})
        self.assertEqual(hub.backend(), "claude")


if __name__ == "__main__":
    unittest.main()
