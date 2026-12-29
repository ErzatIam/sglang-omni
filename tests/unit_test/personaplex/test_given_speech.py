# SPDX-License-Identifier: Apache-2.0
"""Given text takes the place of the model's own words, at the moments the model speaks one."""

from types import SimpleNamespace

import pytest
import torch

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.models.personaplex.architecture import TEXT_EPAD_ID, TEXT_PAD_ID
from sglang_omni.models.personaplex.given_speech import (
    SENTENCE_PAUSE_FRAMES,
    WORD_PAUSE_FRAMES,
    GivenPiece,
    GivenSpeech,
)
from tests.unit_test.fixtures.personaplex_fakes import (
    FakeModel,
    make_request,
    make_runner,
)

OWN_WORD = 9
HELLO, LO, THERE = 101, 102, 103
GIVEN = [
    GivenPiece(token=HELLO, starts_word=True),
    GivenPiece(token=LO, starts_word=False),
    GivenPiece(token=THERE, starts_word=True),
]


def play(given_speech: GivenSpeech, sampled_tokens: list[int]) -> list[int]:
    """The text stream of a session whose model samples these tokens."""
    stream = []
    for sampled_token in sampled_tokens:
        if given_speech.pieces:
            token = given_speech.next_token(sampled_token)
        else:
            token = sampled_token
        given_speech.record(token)
        stream.append(token)
    return stream


def test_the_agent_finishes_its_sentence_then_says_the_text_at_its_own_pace() -> None:
    given_speech = GivenSpeech()
    given_speech.add(GIVEN)
    pause = [TEXT_PAD_ID] * SENTENCE_PAUSE_FRAMES
    word_gap = pause[:-1]
    sampled = [OWN_WORD, *word_gap, OWN_WORD, *pause]
    # The first piece, the rest of its word, a pause the model asks for, and its next word.
    sampled += [TEXT_PAD_ID, TEXT_PAD_ID, TEXT_PAD_ID, TEXT_EPAD_ID, OWN_WORD, OWN_WORD]

    assert play(given_speech, sampled) == [
        OWN_WORD,
        *word_gap,
        OWN_WORD,
        *pause,
        HELLO,
        LO,
        TEXT_PAD_ID,
        TEXT_EPAD_ID,
        THERE,
        OWN_WORD,
    ]


def test_a_model_that_stays_quiet_does_not_hold_the_text_back() -> None:
    given_speech = GivenSpeech()
    given_speech.add(GIVEN)
    stream = play(given_speech, [TEXT_PAD_ID] * 3 * SENTENCE_PAUSE_FRAMES)

    first = stream.index(HELLO)
    assert first == SENTENCE_PAUSE_FRAMES
    assert stream[first + 1] == LO
    assert stream.index(THERE) == first + 2 + WORD_PAUSE_FRAMES


def test_the_runner_speaks_each_sessions_own_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sampled = torch.tensor([OWN_WORD, OWN_WORD, OWN_WORD])
    monkeypatch.setattr(
        ModelRunner, "sample_next_token_ids", lambda *arguments: sampled.clone()
    )
    offline, idle, speaking = (make_request(1) for _ in range(3))
    idle.data.talker_model_inputs["given_speech"] = GivenSpeech()
    speaking.data.talker_model_inputs["given_speech"] = GivenSpeech(
        quiet_frames=SENTENCE_PAUSE_FRAMES
    )
    speaking.data.talker_model_inputs["given_speech"].add(GIVEN)

    token_ids = make_runner(FakeModel(max_batch=3)).sample_next_token_ids(
        SimpleNamespace(), None, None, [offline, idle, speaking]
    )

    assert token_ids.tolist() == [OWN_WORD, OWN_WORD, HELLO]
