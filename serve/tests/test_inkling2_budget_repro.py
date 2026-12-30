"""Minimal CPU-only repro for Inkling 2 reasoning_budget_tokens wrap-up bug on batch_slots=1.

When a server runs with `INFO batch_slots=1`, `ProcessEngine.batch == 1` while `MockEngine(batch=1)`
masks it as `0`. `service.py` previously skipped `reasoning_ban` (`logit_bias` on
`<|content_thinking|>`) whenever `getattr(engine, "batch", 0)` was truthy — including `batch == 1`,
where there are no other slots sharing the bias map. After wrap-up inserts
`<|end_message|><|message_model|>`, the model can reopen `<|content_thinking|>` and burn the
entire remaining token budget in reasoning, ending with `finish_reason == "length"` and no answer.
"""
from __future__ import annotations

import threading
import unittest
from pathlib import Path

from serve.api.logit_bias import REQUEST_KEY as BIAS_KEY
from serve.engine.mock import MockEngine
from serve.models.inkling2 import END, END_TURN, HEADER, OWN_TOKENS, TEXT, THINK, Inkling2
from serve.service import Service
from serve.util.text import ByteTokenizer

TPL_PATH = Path(__file__).resolve().parent / "fixtures/inkling2_chat_template.jinja"


class InkTok(ByteTokenizer):
    SPECIALS = list(OWN_TOKENS)


class Batch1MockEngine(MockEngine):
    """Unlike MockEngine (which coerces batch=1 to 0), mimics ProcessEngine with INFO batch_slots=1."""

    def __init__(self, tok, script_fn):
        super().__init__(tok, "x", max_context=32768, batch=0)
        self.batch = 1
        self.info = {"context": 32768, "logit_bias": len(tok.SPECIALS) + 256}
        self._script_fn = script_fn

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        yield from self._script_fn(ids, max_new, sampling, cancel)


class Inkling2Batch1BudgetRepro(unittest.TestCase):
    def _make_service(self, script_fn):
        tok = InkTok()
        dialect = Inkling2()
        template = dialect.template(TPL_PATH.read_text(encoding="utf-8"))
        engine = Batch1MockEngine(tok, script_fn)
        return Service(engine, tok, template, dialect=dialect), tok

    def test_batch1_wrap_should_ban_thinking_and_prevent_length_with_no_answer(self):
        tok = InkTok()
        think_id = tok.encode(THINK, parse_special=True)[0]
        lead_ids = tok.encode(HEADER, parse_special=True)
        thought_seq = tok.encode(HEADER + THINK + "pondering " * 30, parse_special=True)
        reopen_seq = tok.encode(THINK + "still pondering " * 30, parse_special=True)
        answer_seq = tok.encode(TEXT + "the answer" + END + END_TURN, parse_special=True)

        passes: list[tuple[int, int, dict]] = []

        def script(ids, max_new, sampling, cancel):
            passes.append((len(ids), int(max_new), dict(sampling)))
            banned = (sampling.get(BIAS_KEY) or {}).get(think_id) == -100.0
            if list(ids)[-len(lead_ids):] == lead_ids:
                seq = answer_seq if banned else reopen_seq
            else:
                seq = thought_seq
            for t in seq[:int(max_new)]:
                if cancel.is_set():
                    return
                yield t

        svc, tok = self._make_service(script)
        ids = svc.encode_prompt([{"role": "user", "content": "hi"}], None, {})
        out = list(svc.run(ids, True, None, 40, {"reasoning_budget_tokens": 10}, threading.Event()))
        done = [x for k, x in out if k == "done"][-1]
        content = "".join(e.text for k, e in out if k == "event" and e.kind == "content")

        # Expected once fixed: final pass bans THINK, answers, and finishes with "stop".
        # Current behavior on batch==1: final pass omits BIAS_KEY, reopens THINK, hits finish="length", content="".
        final_sampling = passes[-1][2]
        self.assertEqual(
            (final_sampling.get(BIAS_KEY) or {}).get(think_id),
            -100.0,
            f"THINK was not banned on wrap-up pass (passes={[(n, c, BIAS_KEY in s) for n, c, s in passes]}, "
            f"finish={done['finish']!r}, content={content!r})",
        )
        self.assertEqual(done["finish"], "stop")
        self.assertEqual(content, "the answer")


if __name__ == "__main__":
    unittest.main()
