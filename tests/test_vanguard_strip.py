"""
Vanguard must never see trailing whitespace.

A trailing newline alone moved one human corpus paragraph from logit -4.68
(clean) to +3.21 (red). score_text strips its input; this test fails if that
strip is ever removed. Needs the Vanguard weights in the HF cache, so it skips
on a machine that never ran `aidetect download`.
"""

import os

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")

PARAGRAPH = (
    "Emma's walks through Highbury are rarely just walks. Austen uses the outdoors to move her "
    "heroine out of the drawing room, where every word is overheard, into lanes and shrubberies "
    "where she can misread people at leisure. The strawberry party at Donwell and the outing to "
    "Box Hill both end badly for exactly this reason."
)


def test_trailing_newline_does_not_change_the_score():
    from aidetect import detect
    try:
        device = detect.pick_device()
        tokenizer, model = detect.load_model(device)
    except OSError:
        pytest.skip("Vanguard weights not downloaded")
    plain = detect.score_text(PARAGRAPH, tokenizer, model, device)
    padded = detect.score_text(PARAGRAPH + "\n\n  ", tokenizer, model, device)
    assert plain == padded
