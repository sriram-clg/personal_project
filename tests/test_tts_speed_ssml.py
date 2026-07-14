"""Tests for Cartesia TTS speed SSML helpers and once-per-turn tagging."""

from src.tts_speed_ssml import (
    OncePerTurnSpeedTagger,
    apply_tts_speed_tag,
    speed_tag_for_ratio,
    strip_tts_speed_ssml_prefix,
)


def test_speed_tag_for_ratio():
    assert speed_tag_for_ratio("0.75") == '<speed ratio="0.75"/>'


def test_apply_and_strip_roundtrip():
    tag = '<speed ratio="0.75"/>'
    raw = "Hi, my name is Brandy."
    tagged = apply_tts_speed_tag(raw, tag)
    assert tagged == f"{tag}{raw}"
    assert strip_tts_speed_ssml_prefix(tagged) == raw


def test_apply_idempotent():
    tag = '<speed ratio="0.75"/>'
    already = f"{tag}Hello"
    assert apply_tts_speed_tag(already, tag) == already


def test_once_per_turn_tagger_first_chunk_only():
    tag = '<speed ratio="0.75"/>'
    tagger = OncePerTurnSpeedTagger(tag=tag, disabled=False)
    assert tagger.prepare_chunk("Hello") == f"{tag}Hello"
    assert tagger.prepare_chunk(" world") == " world"


def test_once_per_turn_tagger_skips_empty_before_first_non_empty():
    tag = '<speed ratio="0.75"/>'
    tagger = OncePerTurnSpeedTagger(tag=tag, disabled=False)
    assert tagger.prepare_chunk("") == ""
    assert tagger.prepare_chunk("Hi") == f"{tag}Hi"
    assert tagger.prepare_chunk(" there") == " there"


def test_once_per_turn_tagger_mark_new_turn_resets():
    tag = '<speed ratio="0.75"/>'
    tagger = OncePerTurnSpeedTagger(tag=tag, disabled=False)
    tagger.prepare_chunk("First")
    tagger.prepare_chunk(" second")
    tagger.mark_new_turn()
    assert tagger.prepare_chunk("Again") == f"{tag}Again"


def test_once_per_turn_tagger_disabled():
    tagger = OncePerTurnSpeedTagger(tag='<speed ratio="0.75"/>', disabled=True)
    assert tagger.prepare_chunk("Plain") == "Plain"
