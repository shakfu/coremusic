#!/usr/bin/env python3

import os
import time

from conftest import AMEN_WAV_PATH

from coremusic import capi
from coremusic.base import AudioPlayer


def test_audio_playback():
    """Test audio playback using the AudioPlayer class"""
    print("=== AudioPlayer Test ===")

    # Check if test file exists
    test_file = AMEN_WAV_PATH
    assert os.path.exists(test_file)
    print(f"Found test file: {test_file}")

    # Create AudioPlayer instance
    player = AudioPlayer()
    print("Created AudioPlayer instance")

    # Load the audio file
    print(f"Loading audio file: {test_file}")
    result = player.load_file(test_file)
    print(f"Loaded audio file (result: {result})")

    # Setup audio output
    print("Setting up audio output...")
    result = player.setup_output()
    print(f"Setup audio output (result: {result})")

    # Enable looping for demonstration
    player.set_looping(True)
    print("Enabled looping")

    # Start playback
    print("Starting audio playback...")
    result = player.start()
    print(f"Started playback (result: {result})")

    # Monitor playback briefly (reduced from 10s to 2s to avoid MIDI service interference)
    print("Playback status:")
    for i in range(2):
        is_playing = player.is_playing()
        progress = player.get_progress()
        print(f"  {i + 1:2d}s: Playing={is_playing}, Progress={progress:.3f}")
        time.sleep(1.0)

    # Stop playback
    print("Stopping playback...")
    result = player.stop()
    print(f"Stopped playback (result: {result})")

    # Test reset functionality
    player.reset_playback()
    print("Reset playback to beginning")

    print("AudioPlayer test completed successfully!")


def test_audio_player_play_method():
    """Test that play() method works as an alias for start()"""
    print("=== AudioPlayer play() Method Test ===")

    test_file = AMEN_WAV_PATH
    assert os.path.exists(test_file)

    # Create AudioPlayer instance
    player = AudioPlayer()
    print("Created AudioPlayer instance")

    # Load and setup
    player.load_file(test_file)
    player.setup_output()
    print("Loaded file and setup output")

    # Test play() method
    print("Testing play() method...")
    result = player.play()
    print(f"Called play() (result: {result})")

    # Verify playback started
    time.sleep(0.5)
    assert player.is_playing(), "Player should be playing after play() call"
    print("✓ play() method works correctly")

    # Stop playback
    player.stop()
    print("Stopped playback")

    # Reset and test start() method for comparison
    player.reset_playback()
    print("Testing start() method...")
    result = player.start()
    print(f"Called start() (result: {result})")

    # Verify playback started
    time.sleep(0.5)
    assert player.is_playing(), "Player should be playing after start() call"
    print("✓ start() method works correctly")

    # Stop playback
    player.stop()

    print("✓ Both play() and start() methods work correctly!")


def test_reload_during_playback_stops_then_restarts():
    """load_file() stops the output unit before freeing the playing buffer.

    It once freed the buffer while the render callback could still read it.
    """
    player = AudioPlayer()
    player.load_file(AMEN_WAV_PATH)
    player.setup_output()
    player.set_looping(True)
    player.start()
    try:
        time.sleep(0.2)
        assert player.get_progress() > 0.0

        player.load_file(AMEN_WAV_PATH)
        assert not player.is_playing()
        assert player.get_progress() == 0.0
        time.sleep(0.1)
        assert player.get_progress() == 0.0  # unit stopped: no further rendering

        player.start()
        time.sleep(0.2)
        assert player.is_playing()
        assert player.get_progress() > 0.0
    finally:
        player.stop()


def test_playback_ends_then_restarts(tmp_path):
    """Reaching the end clears playing; start() afterwards plays again.

    Makes no assumption about render speed: CI output devices can render
    faster than real time.
    """
    import wave

    path = tmp_path / "one_second.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(44100)
        # 44100 frames: more than one render callback delivers, so the read
        # just after start() cannot already see the end.
        w.writeframes(b"\x00\x10" * 2 * 44100)

    player = AudioPlayer()
    player.load_file(str(path))
    player.setup_output()
    player.start()
    try:
        deadline = time.time() + 5.0
        while player.is_playing() and time.time() < deadline:
            time.sleep(0.02)
        assert not player.is_playing()
        assert player.get_progress() == 1.0

        player.start()
        restarted_at = player.get_progress()
        assert restarted_at < 1.0  # start() reset the position

        deadline = time.time() + 5.0
        while player.get_progress() <= restarted_at and time.time() < deadline:
            time.sleep(0.01)
        assert player.get_progress() > restarted_at  # rendering resumed
    finally:
        player.stop()


def test_module_test_error():
    error_code = capi.test_error()
    assert error_code
    print(f"Basic module test passed (error code: {error_code})")
