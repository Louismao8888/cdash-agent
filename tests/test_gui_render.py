import pytest

gr = pytest.importorskip("gui_render")


def test_segments_split_code_blocks_whatever_the_model_writes():
    md = "Cause:\n\n```cpp\nint a;\nint b;\n```\ntext after\n~~~\nunclosed\nfence"
    assert gr.segments(md) == [("md", "", "Cause:\n"), ("code", "cpp", "int a;\nint b;"), ("md", "", "text after"),
                               ("code", "", "unclosed\nfence")]
    assert gr.segments("no code") == [("md", "", "no code")]


def test_links_get_labels():
    md = ("see https://my.cdash.org/tests/520334455, and [the PR](https://github.com/sandialabs/Albany/pull/1222) "
          "or https://example.com/x.")
    out = gr.decorate_links(md)
    assert "[🧪 test 520334455](https://my.cdash.org/tests/520334455)," in out
    assert "[🔀 the PR](https://github.com/sandialabs/Albany/pull/1222)" in out
    assert "[https://example.com/x](https://example.com/x)." in out
    assert gr.decorate_links(out) == out                     # idempotent


def test_evidence_refs():
    assert gr.evidence_link("pr:albany#1222")[1] == "https://github.com/sandialabs/Albany/pull/1222"
    assert gr.evidence_link("incident:I261007-151b58")[2] == "I261007-151b58"
    assert gr.evidence_link("test:520334455")[1] == "https://my.cdash.org/tests/520334455"
    label, url, _ = gr.evidence_link("file:albany:src/landIce/A.hpp")
    assert label == "📄 A.hpp" and url.endswith("/blob/master/src/landIce/A.hpp")
    assert gr.evidence_link("something else") == ("something else", None, None)
    assert gr.evidence_link("investigate:I261007-151b58")[2] == "I261007-151b58"     # forms models invent
    label, url, _ = gr.evidence_link("show_diff:albany:b4846c149:src/landIce/B_Def.hpp")
    assert label == "📄 B_Def.hpp" and url.endswith("/blob/master/src/landIce/B_Def.hpp")


def test_split_diff_per_file():
    diff = "diff --git a/x.cpp b/x.cpp\n+a\ndiff --git a/y.h b/y.h\n-b\n"
    assert [p for p, _ in gr.split_diff(diff)] == ["x.cpp", "y.h"]
