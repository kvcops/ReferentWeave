"""Window and merge logic of the coreference model, without loading weights."""

import itertools

from hypothesis import given
from hypothesis import strategies as st

from referentweave.coref import CorefModel, _merge
from referentweave.types import Mention


def planner(window, overlap, seg, context):
    m = object.__new__(CorefModel)
    m.window, m.overlap, m.seg_len, m.context = window, overlap, seg, min(context, seg // 4)
    return m


@given(
    st.integers(0, 3000), st.sets(st.integers(1, 2999)), st.integers(0, 300), st.integers(8, 512), st.integers(0, 200)
)
def test_windows_and_segments_cover_everything(n, cuts, overlap, seg, context):
    m = planner(400, overlap, seg, context)
    cuts = sorted(c for c in cuts if c < n)
    wins = m._windows(n, cuts)
    assert bool(wins) == (n > 0)
    if wins:
        assert wins[0][0] == 0 and wins[-1][1] == n
        for (a1, b1), (a2, b2) in itertools.pairwise(wins):
            assert a1 < a2 and b1 < b2 and b1 - a2 >= overlap
    for a, b in wins:
        segs = m._segments(b - a, [c - a for c in cuts if a < c < b])
        assert [x for _, s, e in segs for x in (s, e)][::2] == [0, *[e for _, _, e in segs][:-1]]
        assert segs[-1][2] == b - a
        assert all(0 <= c <= s < e and e - c <= seg - 2 for c, s, e in segs)


def test_merge_joins_through_shared_mentions_and_keeps_others_apart():
    A, B, C, D, X, Y = (Mention(i * 10, i * 10 + 3, 1.0) for i in range(6))
    weak_b = Mention(B.start, B.end, 0.6)
    got = _merge([[A, weak_b], [B, C], [C, D], [X, Y]])
    assert [[m.start for m in c] for c in got] == [[0, 10, 20, 30], [40, 50]]
    assert got[0][1].confidence == 0.6  # a window's own first mention is always 1.0 and proves nothing
    assert _merge([]) == []
