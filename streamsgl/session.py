"""Ordered prefill and one final generation on a single SGLang session."""

from contextlib import ExitStack

from .config import SamplingParams
from .qwen4 import check_prefix


class Session:
    """Append token IDs without generating. Keep up to three pending IDs for QSA."""

    def __init__(self, *, sampling=SamplingParams(), endpoint=None, engine=None):
        self.sampling = sampling
        self.endpoint = endpoint
        self.engine = engine
        self.committed = 0
        self.pending = []
        self.trace = []
        self.state = "new"

    def __enter__(self):
        if self.state != "new":
            raise RuntimeError("session is single-use")
        with ExitStack() as stack:
            if self.engine is None:
                from .transport import Engine

                self.engine = Engine(self.sampling, self.endpoint)
                stack.callback(self.engine.client.close)
            self.sid = stack.enter_context(self.engine.session())
            self.stack = stack.pop_all()
        self.state = "open"
        return self

    def __exit__(self, *args):
        self.state = "closed"
        self.stack.__exit__(*args)

    def _check(self):
        if self.state != "open":
            raise RuntimeError("expected an open, unsealed session")

    def prefill(self, ids):
        """Append text token IDs. Returns the total committed length."""
        self._check()
        tokens = self.pending + list(ids)
        cut = len(tokens) // 4 * 4
        self.pending = tokens[cut:]
        if cut:
            self._commit(tokens[:cut], [], cut)
        return self.committed

    def _commit(self, ids, images, expanded):
        self._check()
        if expanded <= 0 or expanded % 4:
            raise ValueError("unaligned Qwen4 chunk")
        self.state = "failed"
        stats, _ = self.engine.run(ids, images, sid=self.sid)
        self.trace.append(stats)
        check_prefix(stats, self.committed, expanded)
        if stats["cached"] != self.committed or stats["generated"]:
            raise ValueError("prefix mismatch or unexpected decode")
        self.committed = stats["prompt"]
        self.state = "open"
        return stats

    def generate(self, suffix=()):
        """Finish with the remaining prompt IDs, returning the decoded text."""
        self._check()
        ids = self.pending + list(suffix)
        if not ids:
            raise ValueError("reserve a nonempty suffix for generation")
        self.state = "sealed"
        stats, text = self.engine.run(ids, [], self.sampling.max_new_tokens, self.sid)
        self.trace.append(stats)
        if stats["cached"] != self.committed or stats["prompt"] != self.committed + len(
            ids
        ):
            raise ValueError("seal prefix mismatch")
        return text
