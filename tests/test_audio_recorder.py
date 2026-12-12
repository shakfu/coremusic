"""Tests for capi.AudioRecorder (AudioQueue input driven by run_loop())."""

import time
import wave

import pytest
from conftest import has_audio_input

from coremusic.capi import AudioRecorder

SR = 44100.0
CH = 2


def _record_until_full(recorder, timeout=3.0):
    deadline = time.time() + timeout
    while recorder.is_recording() and time.time() < deadline:
        recorder.run_loop(0.05)


def test_unstarted_recorder_is_empty():
    recorder = AudioRecorder(sample_rate=SR, channels=CH)
    assert not recorder.is_recording()
    assert recorder.get_recorded_frames() == 0
    assert recorder.get_audio_data() == b""
    assert not recorder.has_audio_content()
    with pytest.raises(RuntimeError):
        recorder.save_to_file("/nonexistent/unused.wav")


@has_audio_input
def test_records_until_full_then_stops():
    recorder = AudioRecorder(sample_rate=SR, channels=CH)
    recorder.setup_input(duration=0.3)
    recorder.start()
    _record_until_full(recorder)

    frames = int(0.3 * SR)
    assert not recorder.is_recording()
    assert recorder.get_recorded_frames() == frames
    assert recorder.get_progress() == 1.0
    assert len(recorder.get_audio_data()) == frames * CH * 4


@has_audio_input
def test_restart_after_full_resets_position():
    """start() resets the shared frame/flag word; recording resumes from 0."""
    recorder = AudioRecorder(sample_rate=SR, channels=CH)
    recorder.setup_input(duration=0.3)
    recorder.start()
    _record_until_full(recorder)

    recorder.start()
    assert recorder.is_recording()
    assert recorder.get_recorded_frames() == 0
    recorder.run_loop(0.2)
    assert recorder.get_recorded_frames() > 0

    recorder.stop()
    assert not recorder.is_recording()
    assert recorder.get_recorded_frames() > 0


@has_audio_input
def test_repeat_setup_replaces_queue():
    """A second setup_input() mid-recording leaves a working recorder.

    Disposal of the first queue is not observable from Python; this checks the
    replacement resets state and records to the new size.
    """
    recorder = AudioRecorder(sample_rate=SR, channels=CH)
    recorder.setup_input(duration=0.5)
    recorder.start()
    recorder.run_loop(0.15)
    assert recorder.get_recorded_frames() > 0

    recorder.setup_input(duration=0.1)
    assert not recorder.is_recording()
    assert recorder.get_recorded_frames() == 0
    recorder.run_loop(0.2)
    assert recorder.get_recorded_frames() == 0

    recorder.start()
    _record_until_full(recorder)
    assert recorder.get_recorded_frames() == int(0.1 * SR)


@has_audio_input
def test_save_to_file_writes_recorded_frames(tmp_path):
    recorder = AudioRecorder(sample_rate=SR, channels=CH)
    recorder.setup_input(duration=0.3)
    recorder.start()
    _record_until_full(recorder)

    path = tmp_path / "rec.wav"
    recorder.save_to_file(str(path))
    with wave.open(str(path), "rb") as w:
        assert w.getnchannels() == CH
        assert w.getnframes() == recorder.get_recorded_frames()
