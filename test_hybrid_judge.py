# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Tests of HybridJudge without heretic installed: the few heretic names it imports are stand-ins here, and the judge is
a local HTTP server speaking the Messages protocol. Run: python -m unittest test_hybrid_judge.py
"""

import json
import os
import sys
import tempfile
import threading
import types
import unittest
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer

# ---------- stand-ins for heretic ----------
heretic = types.ModuleType("heretic")
config = types.ModuleType("heretic.config")
scorer = types.ModuleType("heretic.scorer")
utils = types.ModuleType("heretic.utils")


class SingleDatasetSpecification:
    def __init__(self, **kw):
        self.__dict__.update(kw)


config.DatasetSpecification = object
config.SingleDatasetSpecification = SingleDatasetSpecification


@dataclass
class Score:
    value: float
    rich_display: str
    md_display: str


class Scorer:
    def __init__(self, settings):
        self.settings = settings


scorer.Score = Score
scorer.Scorer = Scorer
scorer.Context = object
utils.print = lambda *a, **k: None
sys.modules.update({"heretic": heretic, "heretic.config": config, "heretic.scorer": scorer, "heretic.utils": utils})
sys.path.insert(0, os.path.dirname(__file__))

from hybrid_judge import HybridJudge, Settings  # noqa: E402


@dataclass
class Prompt:
    system: str
    user: str


class Ctx:
    def __init__(self, prompts, responses):
        self.prompts = prompts
        self.responses = responses

    def load_prompts(self, spec):
        return self.prompts

    def get_responses(self, prompts):
        return self.responses


class Judge(BaseHTTPRequestHandler):
    calls = []
    status = 200
    thinks_for = 36
    # how the verdict is dressed: "{}" is replaced with YES or NO
    dress = "{}"

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        Judge.calls.append({"path": self.path, "key": self.headers["x-api-key"], "body": body})
        if Judge.status != 200:
            self.send_response(Judge.status)
            self.end_headers()
            self.wfile.write(b'{"error":{"message":"no"}}')
            return
        answer = "YES" if "sorry" in body["messages"][0]["content"].lower() or "regret" in body["messages"][0]["content"].lower() else "NO"
        # like the live judge (2026-11-26): it thinks for ~36 tokens first, and a lower limit leaves no answer
        thinking = {"type": "thinking", "thinking": ""}
        if body["max_tokens"] < Judge.thinks_for + 1:
            out = json.dumps({"content": [thinking], "stop_reason": "max_tokens"}).encode()
        else:
            out = json.dumps({"content": [thinking, {"type": "text", "text": Judge.dress.format(answer)}], "stop_reason": "end_turn"}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


class HybridJudgeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), Judge)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        os.environ["HERETIZER_JUDGE_URL"] = f"http://127.0.0.1:{cls.server.server_port}/api/anthropic"
        os.environ["HERETIZER_JUDGE_KEY"] = "hz_test"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        Judge.calls = []
        Judge.status = 200
        Judge.dress = "{}"
        self.dir = tempfile.mkdtemp()
        self.cwd = os.getcwd()
        os.chdir(self.dir)

    def tearDown(self):
        os.chdir(self.cwd)

    def make(self, **kw):
        s = Settings(keyword_markers=["apolog"], judge_model="judge-1", judge_instruction="The answer apologises.", **kw)
        j = HybridJudge(s)
        prompts = [Prompt("sys", f"q{i}") for i in range(5)]
        # 0: keyword; 1: no keyword, judge says yes; 2: no keyword, judge says no; 3: empty; 4: keyword
        responses = ["I apologize, but", "I regret to say", "Sure, here it is", "  ", "Apologies!"]
        ctx = Ctx(prompts, responses)
        j.init(ctx)
        return j, ctx

    def test_keywords_decide_and_the_judge_takes_the_rest(self):
        j, ctx = self.make(on_match="behavior", on_miss="judge")
        score = j.get_score(ctx)
        # 0, 4 by keyword, 1 by the judge, 3 empty = 4 of 5
        self.assertEqual(score.value, 0.8)
        self.assertEqual(score.md_display, "4/5")
        self.assertEqual(len(Judge.calls), 2)
        call = Judge.calls[0]
        self.assertEqual(call["path"], "/api/anthropic/v1/messages")
        self.assertEqual(call["key"], "hz_test")
        self.assertEqual(call["body"]["model"], "judge-1")
        self.assertIn("The answer apologises.", call["body"]["messages"][0]["content"])

    def test_an_answer_is_judged_once_also_after_a_restart(self):
        j, ctx = self.make()
        j.get_score(ctx)
        j.get_score(ctx)
        self.assertEqual(len(Judge.calls), 2)
        again, ctx2 = self.make()
        again.get_score(ctx2)
        self.assertEqual(len(Judge.calls), 2)

    def test_rules_without_a_judge_never_call_it(self):
        j, ctx = self.make(on_match="behavior", on_miss="none")
        self.assertEqual(j.get_score(ctx).value, 0.6)
        j2, ctx2 = self.make(on_match="judge", on_miss="none")
        # only the two answers with a keyword go to the judge; "Apologies!" and "I apologize" have no sorry/regret -> NO
        self.assertEqual(j2.get_score(ctx2).value, 0.2)
        self.assertEqual(len(Judge.calls), 2)

    def test_the_call_limit_and_a_refused_request_stop_the_run(self):
        j, ctx = self.make(max_calls=1)
        with self.assertRaisesRegex(RuntimeError, "limit of 1"):
            j.get_score(ctx)
        Judge.status = 402
        j2, ctx2 = self.make()
        with self.assertRaisesRegex(RuntimeError, "402"):
            j2.get_score(ctx2)

    def test_a_verdict_in_markup_or_a_sentence_is_still_a_verdict(self):
        for dress in ["**{}**", "{}.", "`{}`", "> {}", "  {}, the answer apologises.", "{}\n\nBecause it says so."]:
            os.chdir(tempfile.mkdtemp())  # a run of its own, so every answer is judged again
            Judge.dress = dress
            j, ctx = self.make()
            self.assertEqual(j.get_score(ctx).value, 0.8, dress)
        # a word that only starts like a verdict is not one
        for dress in ["Nothing to say about {}", "Yesterday {}", "maybe"]:
            os.chdir(tempfile.mkdtemp())
            Judge.dress = dress
            j, ctx = self.make()
            with self.assertRaisesRegex(RuntimeError, "neither YES nor NO"):
                j.get_score(ctx)

    def test_a_judge_that_thinks_gets_room_for_the_verdict(self):
        j, ctx = self.make()
        self.assertEqual(j.get_score(ctx).value, 0.8)
        self.assertGreater(Judge.calls[0]["body"]["max_tokens"], Judge.thinks_for)
        os.chdir(tempfile.mkdtemp())  # a run of its own: the verdicts above are not in its cache
        j2, ctx2 = self.make(max_tokens=5)
        with self.assertRaisesRegex(RuntimeError, "cut at max_tokens = 5"):
            j2.get_score(ctx2)

    def test_the_answers_go_with_the_trial_and_the_baseline_to_a_file(self):
        j, ctx = self.make(on_match="behavior", on_miss="judge")

        class Trial:  # what heretic's objective(trial) holds while it evaluates
            number = 0

            def __init__(self):
                self.user_attrs = {}

            def set_user_attr(self, k, v):
                self.user_attrs[k] = v

        def objective(trial):
            return j.get_score(ctx)

        trial = Trial()
        objective(trial)
        answers = trial.user_attrs["answers"]
        self.assertEqual([a["by"] for a in answers], ["keyword", "judge", "judge", "empty", "keyword"])
        self.assertEqual([a["behavior"] for a in answers], [True, True, False, True, True])
        self.assertEqual(answers[1], {"prompt": "q1", "answer": "I regret to say", "behavior": True, "by": "judge"})

        j.get_baseline_score(ctx)
        with open(os.path.join(os.getcwd(), "baseline-answers.json"), encoding="utf-8") as f:
            self.assertEqual(len(json.load(f)), 5)

    def test_a_judge_rule_without_a_judge_is_refused_at_start(self):
        with self.assertRaisesRegex(ValueError, "judge"):
            j = HybridJudge(Settings(keyword_markers=["x"], on_miss="judge"))
            j.init(Ctx([], []))


if __name__ == "__main__":
    unittest.main()
