import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from history import DayStore  # noqa: E402
from llm import ChatResult  # noqa: E402
from repos import REPOS_DIR, Repos  # noqa: E402
from store import Store  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures" / "data"
HAVE_REPOS = all((REPOS_DIR / f"{n}.git" / "HEAD").exists() for n in ("albany", "trilinos", "ali-perf-tests", "ali-perf-data"))
needs_repos = pytest.mark.skipif(not HAVE_REPOS, reason="local clones in data/repos are not available")


@pytest.fixture
def ds(tmp_path):
    shutil.copytree(FIXTURES, tmp_path / "data")
    return DayStore(offline=True, data_dir=tmp_path / "data")


@pytest.fixture
def store():
    return Store(":memory:")


@pytest.fixture
def repos(store):
    return Repos(store, offline=True)


class FakeLLM:
    """Scripted stand-in for llm.LLMClient: each entry is ("text", str), ("tools", [(name, args_dict)]) or
    ("raise", exception)."""

    def __init__(self, script, usage=None):
        self.script, self.calls = list(script), []
        self.usage = usage or {"prompt": 100, "completion": 10, "cached": 0, "cost": 0.0}

    def chat(self, model, messages, tools=None, tool_choice=None, max_tokens=0, extra_body=None, response_format=None,
             timeout_s=None):
        self.calls.append({"model": model, "messages": messages, "tools": tools, "tool_choice": tool_choice,
                           "response_format": response_format, "timeout_s": timeout_s})
        kind, payload = self.script.pop(0)
        if kind == "raise":
            raise payload
        if kind == "text":
            return ChatResult(payload, [], {"role": "assistant", "content": payload}, "stop", model, dict(self.usage))
        calls = [{"id": f"call{i}", "type": "function", "function": {"name": n, "arguments": __import__("json").dumps(a)}}
                 for i, (n, a) in enumerate(payload)]
        return ChatResult(None, calls, {"role": "assistant", "content": None, "tool_calls": calls}, "tool_calls",
                          model, dict(self.usage))


@pytest.fixture
def fake_llm():
    return FakeLLM
