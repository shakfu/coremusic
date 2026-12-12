"""Audio file and format classes for coremusic.

This module provides classes for working with audio files and formats:
- AudioFormat: Represents audio stream format (sample rate, channels, etc.)
- AudioFile: Read audio files
- AudioFileStream: Parse streaming audio data
- AudioConverter: Convert between audio formats
- ExtendedAudioFile: High-level audio file I/O with automatic conversion
- AudioBuffer: Audio buffer for queue operations
- AudioQueue: Audio queue for buffered playback/recording
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import TYPE_CHECKING, Any

from coremusic import capi
from coremusic.constants.audio import LinearPCMFormatFlag
from coremusic.exceptions import (
    FRAMEWORK_ERRORS,
    AudioConverterError,
    AudioFileError,
    AudioQueueError,
)

# Check if NumPy is available
try:
    import numpy as np
    from numpy.typing import NDArray

    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False
    np = None  # type: ignore
    if TYPE_CHECKING:
        from numpy.typing import NDArray

__all__ = [
    "AudioBuffer",
    "AudioConverter",
    "AudioFile",
    "AudioFileStream",
    "AudioFormat",
    "AudioQueue",
    "ExtendedAudioFile",
]

# Compressed codecs coremusic can encode via ExtAudioFile. These are the FourCC
# format IDs (not container/file types); the container is chosen from the output
# extension. AAC also covers the .m4a and .aac (ADTS) containers.
_COMPRESSED_FORMAT_IDS = frozenset({"aac ", "alac", "flac"})


def _bytes_per_channel(format: Any) -> int:
    """Bytes one channel's sample occupies, or 0 when the format omits the size."""
    if format.channels_per_frame <= 0 or format.bytes_per_frame <= 0:
        return 0
    return int(format.bytes_per_frame // format.channels_per_frame)


def is_packed_int24(format: Any) -> bool:
    """True when 24-bit samples are stored in three bytes rather than padded."""
    return format.bits_per_channel == 24 and _bytes_per_channel(format) == 3


def _decode_packed_int24(data: bytes, big_endian: bool) -> NDArray[Any]:
    """Widen three-byte PCM samples to int32, keeping the 24-bit value range."""
    usable = len(data) - len(data) % 3
    raw = np.frombuffer(data[:usable], dtype=np.uint8).reshape(-1, 3)
    if big_endian:
        raw = raw[:, ::-1]
    value = (
        raw[:, 0].astype(np.int32)
        | (raw[:, 1].astype(np.int32) << 8)
        | (raw[:, 2].astype(np.int32) << 16)
    )
    # Bit 23 is the sign bit; fold the unsigned reading back into two's complement.
    return np.where(value >= 0x800000, value - 0x1000000, value).astype(np.int32)


def pcm_numpy_dtype(format: Any) -> np.dtype[Any]:
    """NumPy dtype for a linear PCM format description.

    Args:
        format: AudioFormat or AudioStreamBasicDescription

    Returns:
        NumPy dtype matching depth, signedness and byte order

    Raises:
        ImportError: If NumPy is not available
        ValueError: If the format is not PCM, or is packed 24-bit, which has no
            NumPy dtype -- decode it with pcm_bytes_to_numpy() instead
    """
    if not NUMPY_AVAILABLE:
        raise ImportError("NumPy is not available. Install numpy to use this feature.")

    if not format.is_pcm:
        raise ValueError(
            f"Cannot convert non-PCM format '{format.format_id}' to NumPy dtype"
        )

    is_float = bool(format.format_flags & LinearPCMFormatFlag.IS_FLOAT)
    is_signed = bool(format.format_flags & LinearPCMFormatFlag.IS_SIGNED_INTEGER)
    # CoreAudio describes byte order in the flags; without the dtype byte order
    # a big-endian stream would be read as little-endian.
    byte_order = ">" if format.format_flags & LinearPCMFormatFlag.IS_BIG_ENDIAN else "<"

    if is_float:
        if format.bits_per_channel == 32:
            return np.dtype(byte_order + "f4")
        elif format.bits_per_channel == 64:
            return np.dtype(byte_order + "f8")
        raise ValueError(f"Unsupported float bit depth: {format.bits_per_channel}")

    # 8-bit PCM is unsigned unless flagged signed, which is the CoreAudio
    # convention. At 16 bits and above unsigned PCM does not occur in practice,
    # so an unflagged format is read as signed rather than reinterpreting real
    # samples as unsigned and corrupting them.
    if format.bits_per_channel == 8:
        return np.dtype("i1" if is_signed else "u1")
    elif format.bits_per_channel == 16:
        return np.dtype(byte_order + "i2")
    elif format.bits_per_channel == 24:
        if is_packed_int24(format):
            raise ValueError(
                "Packed 24-bit PCM has no NumPy dtype; decode it with "
                "pcm_bytes_to_numpy()"
            )
        # Otherwise the stream pads each sample out to four bytes.
        return np.dtype(byte_order + "i4")
    elif format.bits_per_channel == 32:
        return np.dtype(byte_order + "i4")
    raise ValueError(f"Unsupported integer bit depth: {format.bits_per_channel}")


def pcm_bytes_to_numpy(data: bytes, format: Any) -> NDArray[Any]:
    """Decode interleaved PCM bytes into a flat NumPy sample array.

    Args:
        data: Raw interleaved sample bytes
        format: AudioFormat or AudioStreamBasicDescription describing the bytes

    Returns:
        Flat NumPy array of samples, not yet split by channel
    """
    if is_packed_int24(format):
        big_endian = bool(format.format_flags & LinearPCMFormatFlag.IS_BIG_ENDIAN)
        return _decode_packed_int24(data, big_endian)
    return np.frombuffer(data, dtype=pcm_numpy_dtype(format))


class AudioFormat:
    """Pythonic representation of AudioStreamBasicDescription"""

    def __init__(
        self,
        sample_rate: float,
        format_id: str,
        format_flags: int = 0,
        bytes_per_packet: int = 0,
        frames_per_packet: int = 0,
        bytes_per_frame: int = 0,
        channels_per_frame: int = 2,
        bits_per_channel: int = 16,
    ):
        self.sample_rate = sample_rate
        self.format_id = format_id
        self.format_flags = format_flags
        self.bytes_per_packet = bytes_per_packet
        self.frames_per_packet = frames_per_packet
        self.bytes_per_frame = bytes_per_frame
        self.channels_per_frame = channels_per_frame
        self.bits_per_channel = bits_per_channel

    @classmethod
    def from_asbd_bytes(cls, data: bytes) -> AudioFormat:
        """Parse an AudioStreamBasicDescription (40 bytes) into an AudioFormat.

        Args:
            data: Raw ASBD bytes (at least 40 bytes)

        Returns:
            AudioFormat with parsed fields

        Raises:
            ValueError: If data is too short
        """
        if len(data) < 40:
            raise ValueError(f"ASBD data too short: {len(data)} bytes (need 40)")
        (
            sample_rate,
            format_id_int,
            format_flags,
            bytes_per_packet,
            frames_per_packet,
            bytes_per_frame,
            channels_per_frame,
            bits_per_channel,
            _reserved,
        ) = struct.unpack("<dLLLLLLLL", data[:40])
        format_id = capi.int_to_fourchar(format_id_int)
        return cls(
            sample_rate=sample_rate,
            format_id=format_id,
            format_flags=format_flags,
            bytes_per_packet=bytes_per_packet,
            frames_per_packet=frames_per_packet,
            bytes_per_frame=bytes_per_frame,
            channels_per_frame=channels_per_frame,
            bits_per_channel=bits_per_channel,
        )

    @classmethod
    def pcm(
        cls,
        sample_rate: float = 44100.0,
        channels: int = 2,
        bits: int = 16,
        is_float: bool = False,
        big_endian: bool = False,
    ) -> AudioFormat:
        """Create a packed PCM AudioFormat with correctly computed derived fields.

        Args:
            sample_rate: Sample rate in Hz (default: 44100.0)
            channels: Number of channels (default: 2)
            bits: Bits per sample (default: 16)
            is_float: If True, create float format; otherwise signed integer
            big_endian: If True, mark the samples as big-endian. macOS is
                little-endian natively, so set this only for containers that
                require it, such as AIFF.

        Returns:
            AudioFormat with all ASBD fields correctly computed
        """
        bytes_per_sample = bits // 8
        bytes_per_frame = bytes_per_sample * channels
        # Samples are contiguous with no padding bits, so IsPacked always
        # applies here. Omitting it produced an ASBD CoreAudio rejects for
        # containers such as WAV.
        flags = int(LinearPCMFormatFlag.IS_PACKED)
        if is_float:
            flags |= int(LinearPCMFormatFlag.IS_FLOAT)
        else:
            flags |= int(LinearPCMFormatFlag.IS_SIGNED_INTEGER)
        if big_endian:
            flags |= int(LinearPCMFormatFlag.IS_BIG_ENDIAN)
        return cls(
            sample_rate=sample_rate,
            format_id="lpcm",
            format_flags=int(flags),
            bytes_per_packet=bytes_per_frame,
            frames_per_packet=1,
            bytes_per_frame=bytes_per_frame,
            channels_per_frame=channels,
            bits_per_channel=bits,
        )

    @classmethod
    def aac(cls, sample_rate: float = 44100.0, channels: int = 2) -> AudioFormat:
        """Create an AAC (lossy) compressed format description.

        The returned description is suitable as the *file* format when creating
        an ExtAudioFile for encoding; the PCM feed is supplied separately as the
        client format. CoreAudio fills in the encoder-specific fields, so the
        packet/frame/bit fields are left at their canonical AAC values.

        Args:
            sample_rate: Sample rate in Hz (default: 44100.0)
            channels: Number of channels (default: 2)
        """
        return cls(
            sample_rate=sample_rate,
            format_id="aac ",
            format_flags=0,
            bytes_per_packet=0,
            frames_per_packet=1024,
            bytes_per_frame=0,
            channels_per_frame=channels,
            bits_per_channel=0,
        )

    @classmethod
    def alac(cls, sample_rate: float = 44100.0, channels: int = 2) -> AudioFormat:
        """Create an Apple Lossless (ALAC) compressed format description.

        Args:
            sample_rate: Sample rate in Hz (default: 44100.0)
            channels: Number of channels (default: 2)
        """
        return cls(
            sample_rate=sample_rate,
            format_id="alac",
            format_flags=0,
            bytes_per_packet=0,
            frames_per_packet=4096,
            bytes_per_frame=0,
            channels_per_frame=channels,
            bits_per_channel=0,
        )

    @classmethod
    def flac(cls, sample_rate: float = 44100.0, channels: int = 2) -> AudioFormat:
        """Create a FLAC (lossless) compressed format description.

        Args:
            sample_rate: Sample rate in Hz (default: 44100.0)
            channels: Number of channels (default: 2)
        """
        return cls(
            sample_rate=sample_rate,
            format_id="flac",
            format_flags=0,
            bytes_per_packet=0,
            frames_per_packet=4096,
            bytes_per_frame=0,
            channels_per_frame=channels,
            bits_per_channel=0,
        )

    @property
    def is_pcm(self) -> bool:
        """Check if this is a PCM format"""
        return self.format_id == "lpcm"

    @property
    def is_compressed(self) -> bool:
        """Check if this is a compressed (non-PCM) format coremusic can encode."""
        return self.format_id in _COMPRESSED_FORMAT_IDS

    @property
    def is_stereo(self) -> bool:
        """Check if this is stereo (2 channels)"""
        return self.channels_per_frame == 2

    @property
    def is_mono(self) -> bool:
        """Check if this is mono (1 channel)"""
        return self.channels_per_frame == 1

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary format for functional API"""
        format_id_int = (
            capi.fourchar_to_int(self.format_id)
            if isinstance(self.format_id, str)
            else self.format_id
        )

        return {
            "sample_rate": self.sample_rate,
            "format_id": format_id_int,
            "format_flags": self.format_flags,
            "bytes_per_packet": self.bytes_per_packet,
            "frames_per_packet": self.frames_per_packet,
            "bytes_per_frame": self.bytes_per_frame,
            "channels_per_frame": self.channels_per_frame,
            "bits_per_channel": self.bits_per_channel,
        }

    def to_numpy_dtype(self) -> np.dtype[Any]:
        """
        Convert audio format to NumPy dtype for audio data arrays.

        Returns:
            NumPy dtype object suitable for audio data representation

        Raises:
            ImportError: If NumPy is not available
            ValueError: If format cannot be converted to NumPy dtype
        """
        return pcm_numpy_dtype(self)

    def __repr__(self) -> str:
        return (
            f"AudioFormat({self.sample_rate}Hz, {self.format_id}, "
            f"channels={self.channels_per_frame}, bits={self.bits_per_channel})"
        )


class AudioFile(capi.CoreAudioObject):
    """High-level audio file operations with automatic resource management"""

    def __init__(self, path: str | Path, *, writable: bool = False):
        super().__init__()
        self._path = str(path)
        self._format: AudioFormat | None = None
        self._is_open = False
        self._writable = writable

    def open(self) -> AudioFile:
        """Open the audio file"""
        self._ensure_not_disposed()
        if not self._is_open:
            try:
                permissions = 3 if self._writable else 1  # READ_WRITE or READ
                file_id = capi.audio_file_open_url(self._path, permissions)
                self._set_object_id(file_id)
                self._is_open = True
            except Exception as e:
                raise AudioFileError(f"Failed to open file {self._path}: {e}") from e
        return self

    def close(self) -> None:
        """Close the audio file"""
        if self._is_open:
            try:
                capi.audio_file_close(self.object_id)
            except Exception as e:
                raise AudioFileError(f"Failed to close file: {e}") from e
            finally:
                self._is_open = False
                self.dispose()

    def __enter__(self) -> AudioFile:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    @property
    def format(self) -> AudioFormat:
        """Get the audio format of the file"""
        self._ensure_not_disposed()
        if not self._is_open:
            self.open()

        if self._format is None:
            try:
                format_data = capi.audio_file_get_property(
                    self.object_id, capi.get_audio_file_property_data_format()
                )
                self._format = AudioFormat.from_asbd_bytes(format_data)
            except Exception as e:
                raise AudioFileError(f"Failed to get format: {e}") from e

        return self._format

    def read_packets(self, start_packet: int, packet_count: int) -> tuple[bytes, int]:
        """Read audio packets from the file.

        Args:
            start_packet: Starting packet index (must be non-negative)
            packet_count: Number of packets to read (must be positive)

        Returns:
            Tuple of (audio_data_bytes, packets_read)

        Raises:
            ValueError: If start_packet < 0 or packet_count <= 0
            AudioFileError: If reading fails

        Example::

            from coremusic.audio import AudioFile

            # Read audio data in chunks
            with AudioFile("audio.wav") as audio:
                chunk_size = 4096
                offset = 0

                while True:
                    data, packets_read = audio.read_packets(offset, chunk_size)
                    if packets_read == 0:
                        break
                    # Process data...
                    offset += packets_read
        """
        if start_packet < 0:
            raise ValueError(f"start_packet must be non-negative, got {start_packet}")
        if packet_count <= 0:
            raise ValueError(f"packet_count must be positive, got {packet_count}")

        self._ensure_not_disposed()
        if not self._is_open:
            self.open()

        try:
            return capi.audio_file_read_packets(
                self.object_id, start_packet, packet_count
            )
        except Exception as e:
            raise AudioFileError(f"Failed to read packets: {e}") from e

    def read_as_numpy(
        self, start_packet: int = 0, packet_count: int | None = None
    ) -> NDArray[Any]:
        """
        Read audio data from the file as a NumPy array.

        Args:
            start_packet: Starting packet index (default: 0)
            packet_count: Number of packets to read (default: all remaining packets)

        Returns:
            NumPy array with shape (frames, channels) for multi-channel audio,
            or (frames,) for mono audio. The dtype is determined by the audio format.

        Raises:
            ImportError: If NumPy is not available
            AudioFileError: If reading fails

        Example:

            with AudioFile("audio.wav") as audio:
                data = audio.read_as_numpy()
                print(f"Shape: {data.shape}, dtype: {data.dtype}")

            # output: Shape: (44100, 2), dtype: int16
        """
        if not NUMPY_AVAILABLE:
            raise ImportError(
                "NumPy is not available. Install numpy to use this feature."
            )

        if start_packet < 0:
            raise ValueError(f"start_packet must be non-negative, got {start_packet}")
        if packet_count is not None and packet_count <= 0:
            raise ValueError(f"packet_count must be positive, got {packet_count}")

        self._ensure_not_disposed()
        if not self._is_open:
            self.open()

        try:
            # Get format information
            format = self.format

            # If packet_count not specified, read all remaining packets
            if packet_count is None:
                # Get total packet count from file
                packet_count_data = capi.audio_file_get_property(
                    self.object_id,
                    capi.get_audio_file_property_audio_data_packet_count(),
                )
                if len(packet_count_data) >= 8:
                    total_packets = struct.unpack("<Q", packet_count_data[:8])[0]
                    packet_count = total_packets - start_packet
                else:
                    raise AudioFileError("Cannot determine packet count")

            # Read the raw audio data. A file with no frames is valid, but
            # AudioFileReadPacketData rejects a zero packet count.
            if packet_count <= 0:
                data_bytes = b""
            else:
                data_bytes, _actual_count = capi.audio_file_read_packets(
                    self.object_id, start_packet, packet_count
                )

            # Convert bytes to NumPy array
            audio_data = pcm_bytes_to_numpy(data_bytes, format)

            # Reshape for multi-channel audio
            # Audio data is typically interleaved: L R L R L R ...
            if format.channels_per_frame > 1:
                # Calculate number of frames
                samples_per_frame = format.channels_per_frame
                num_frames = len(audio_data) // samples_per_frame

                # Reshape to (frames, channels)
                audio_data = audio_data[: num_frames * samples_per_frame].reshape(
                    num_frames, samples_per_frame
                )

            return audio_data

        except Exception as e:
            if isinstance(e, (ImportError, AudioFileError)):
                raise
            raise AudioFileError(f"Failed to read as NumPy array: {e}") from e

    def get_property(self, property_id: int) -> bytes:
        """Get a property from the audio file"""
        self._ensure_not_disposed()
        if not self._is_open:
            self.open()

        try:
            return capi.audio_file_get_property(self.object_id, property_id)
        except Exception as e:
            raise AudioFileError(f"Failed to get property: {e}") from e

    def set_property(self, property_id: int, data: bytes) -> None:
        """Set a property on the audio file.

        The file must have been opened with writable=True.
        """
        self._ensure_not_disposed()
        if not self._is_open:
            self.open()

        try:
            capi.audio_file_set_property(self.object_id, property_id, data)
        except Exception as e:
            raise AudioFileError(f"Failed to set property: {e}") from e

    @property
    def metadata(self) -> dict[str, Any] | None:
        """Read the info dictionary metadata from the audio file.

        Returns a dict with string keys and string/number/bytes values,
        or None if the file format does not support metadata.
        """
        self._ensure_not_disposed()
        if not self._is_open:
            self.open()

        try:
            return capi.audio_file_read_info_dictionary(self.object_id)
        except FRAMEWORK_ERRORS:
            return None

    def set_metadata(self, tags: dict[str, Any]) -> None:
        """Write metadata tags to the audio file.

        The file must have been opened with writable=True.
        Keys should be strings. Values can be str, int, or float.

        Common keys: 'title', 'artist', 'album', 'genre', 'year',
        'track number', 'comments', 'approximate duration in seconds'.
        """
        self._ensure_not_disposed()
        if not self._is_open:
            self.open()
        if not self._writable:
            raise AudioFileError(
                "File not opened for writing. Use AudioFile(path, writable=True)."
            )

        try:
            capi.audio_file_write_info_dictionary(self.object_id, tags)
        except Exception as e:
            raise AudioFileError(f"Failed to write metadata: {e}") from e

    @property
    def path(self) -> str:
        """Path the file was opened from"""
        return self._path

    @property
    def packet_count(self) -> int:
        """Number of audio packets in the file.

        For uncompressed PCM one packet is one frame, so this is also the frame
        count. It is the upper bound for :meth:`read_packets`.
        """
        self._ensure_not_disposed()
        if not self._is_open:
            self.open()

        try:
            packet_count_data = capi.audio_file_get_property(
                self.object_id,
                capi.get_audio_file_property_audio_data_packet_count(),
            )
        except Exception as e:
            raise AudioFileError(f"Failed to get packet count: {e}") from e

        if len(packet_count_data) < 8:
            raise AudioFileError("File reported no packet count")
        count: int = struct.unpack("<Q", packet_count_data[:8])[0]
        return count

    @property
    def duration(self) -> float:
        """Duration in seconds"""
        self._ensure_not_disposed()
        if not self._is_open:
            self.open()

        try:
            # Try to get estimated duration property
            duration_data = capi.audio_file_get_property(
                self.object_id, capi.get_audio_file_property_estimated_duration()
            )
            if len(duration_data) >= 8:
                # Duration is a Float64 (double)
                duration: float = struct.unpack("<d", duration_data[:8])[0]
                return duration
            else:
                # Fallback: calculate from packet count and sample rate
                packet_count_data = capi.audio_file_get_property(
                    self.object_id,
                    capi.get_audio_file_property_audio_data_packet_count(),
                )
                if len(packet_count_data) >= 8:
                    packet_count = struct.unpack("<Q", packet_count_data[:8])[0]
                    format = self.format
                    if format.sample_rate > 0:
                        calculated: float = (
                            packet_count * format.frames_per_packet / format.sample_rate
                        )
                        return calculated
                return 0.0
        except FRAMEWORK_ERRORS:
            # If all methods fail, return 0.0
            return 0.0

    def __repr__(self) -> str:
        status = "open" if self._is_open else "closed"
        return f"AudioFile({self._path}, {status})"

    def dispose(self) -> None:
        """Dispose of the audio file"""
        if not self.is_disposed:
            if self._is_open:
                try:
                    capi.audio_file_close(self.object_id)
                except FRAMEWORK_ERRORS:
                    pass  # Best effort cleanup
                finally:
                    self._is_open = False
            super().dispose()


class AudioFileStream(capi.CoreAudioObject):
    """Audio file stream for parsing audio data"""

    def __init__(self, file_type_hint: int = 0):
        super().__init__()
        self._file_type_hint = file_type_hint
        self._is_open = False

    def open(self) -> AudioFileStream:
        """Open the audio file stream"""
        self._ensure_not_disposed()
        if not self._is_open:
            try:
                stream_id = capi.audio_file_stream_open()
                self._set_object_id(stream_id)
                self._is_open = True
            except Exception as e:
                raise AudioFileError(f"Failed to open stream: {e}") from e
        return self

    def close(self) -> None:
        """Close the audio file stream"""
        if self._is_open:
            try:
                capi.audio_file_stream_close(self.object_id)
            except Exception as e:
                raise AudioFileError(f"Failed to close stream: {e}") from e
            finally:
                self._is_open = False
                self.dispose()

    @property
    def ready_to_produce_packets(self) -> bool:
        """Whether enough of the stream has been parsed to start producing packets.

        False until the parser has seen the header, so callers feeding a stream
        incrementally can poll this to know when ``parse_bytes`` has yielded a
        usable format.
        """
        self._ensure_not_disposed()
        if not self._is_open:
            return False
        try:
            value = capi.audio_file_stream_get_property(
                self.object_id,
                capi.get_audio_file_stream_property_ready_to_produce_packets(),
            )
        except RuntimeError:
            # CoreAudio reports the property as absent until the header parses.
            return False
        return bool(value)

    def parse_bytes(self, data: bytes) -> None:
        """Parse audio data bytes from a streaming source

        Used for parsing audio file data incrementally, such as when
        reading from a network stream or progressive download.

        Args:
            data: Raw audio file data bytes (e.g., WAV, MP3, AAC chunks)

        Raises:
            AudioFileError: If parsing fails

        Example:

            stream = AudioFileStream()
            with open("audio.mp3", "rb") as f:
                while chunk := f.read(4096):
                    stream.parse_bytes(chunk)
                    if stream.ready_to_produce_packets:
                        # Process parsed packets
                        pass
        """
        self._ensure_not_disposed()
        if not self._is_open:
            self.open()
        try:
            capi.audio_file_stream_parse_bytes(self.object_id, data)
        except Exception as e:
            raise AudioFileError(f"Failed to parse bytes: {e}") from e

    def seek(self, packet_offset: int) -> None:
        """Seek to packet offset.

        Args:
            packet_offset: Packet offset to seek to (must be non-negative)

        Raises:
            ValueError: If packet_offset < 0
            AudioFileError: If stream not open or seek fails
        """
        if packet_offset < 0:
            raise ValueError(f"packet_offset must be non-negative, got {packet_offset}")

        self._ensure_not_disposed()
        if not self._is_open:
            raise AudioFileError("Stream not open")
        try:
            capi.audio_file_stream_seek(self.object_id, packet_offset)
        except Exception as e:
            raise AudioFileError(f"Failed to seek: {e}") from e

    def get_property(self, property_id: int) -> bytes:
        """Get a property from the audio file stream"""
        self._ensure_not_disposed()
        if not self._is_open:
            raise AudioFileError("Stream not open")
        try:
            return capi.audio_file_stream_get_property(self.object_id, property_id)
        except Exception as e:
            raise AudioFileError(f"Failed to get property: {e}") from e

    def __repr__(self) -> str:
        status = "open" if self._is_open else "closed"
        return f"AudioFileStream({status})"

    def dispose(self) -> None:
        """Dispose of the audio file stream"""
        if not self.is_disposed:
            if self._is_open:
                try:
                    capi.audio_file_stream_close(self.object_id)
                except FRAMEWORK_ERRORS:
                    pass  # Best effort cleanup
                finally:
                    self._is_open = False
            super().dispose()


class AudioConverter(capi.CoreAudioObject):
    """Audio format converter for sample rate and format conversion

    Provides high-level interface for converting between audio formats,
    sample rates, bit depths, and channel configurations.
    """

    def __init__(self, source_format: AudioFormat, dest_format: AudioFormat):
        """Create an AudioConverter

        Args:
            source_format: Source audio format
            dest_format: Destination audio format

        Raises:
            AudioConverterError: If converter creation fails
        """
        super().__init__()
        self._source_format = source_format
        self._dest_format = dest_format

        try:
            converter_id = capi.audio_converter_new(
                source_format.to_dict(), dest_format.to_dict()
            )
            self._set_object_id(converter_id)
        except Exception as e:
            raise AudioConverterError(f"Failed to create converter: {e}") from e

    @property
    def source_format(self) -> AudioFormat:
        """Get source audio format"""
        return self._source_format

    @property
    def dest_format(self) -> AudioFormat:
        """Get destination audio format"""
        return self._dest_format

    def convert(self, audio_data: bytes) -> bytes:
        """Convert audio data from source to destination format

        This method uses the simple buffer-based API (AudioConverterConvertBuffer)
        which only supports conversions where the input/output sizes are predictable.
        For complex conversions (sample rate, bit depth), use convert_with_callback().

        Args:
            audio_data: Input audio data in source format (raw PCM samples)

        Returns:
            Converted audio data in destination format

        Raises:
            AudioConverterError: If conversion fails

        Example:

            # Convert stereo to mono (simple format conversion)
            source = AudioFormat(44100.0, 'lpcm', channels_per_frame=2, bits_per_channel=16)
            dest = AudioFormat(44100.0, 'lpcm', channels_per_frame=1, bits_per_channel=16)

            with AudioConverter(source, dest) as converter:
                stereo_data = b'\\x00\\x00\\xff\\xff' * 1024  # Raw 16-bit stereo samples
                mono_data = converter.convert(stereo_data)
        """
        self._ensure_not_disposed()
        try:
            return capi.audio_converter_convert_buffer(self.object_id, audio_data)
        except Exception as e:
            raise AudioConverterError(f"Failed to convert audio: {e}") from e

    def convert_with_callback(
        self,
        input_data: bytes,
        input_packet_count: int,
        output_packet_count: int | None = None,
    ) -> bytes:
        """Convert audio using callback-based API for complex conversions

        This method supports all types of conversions including:
        - Sample rate changes (e.g., 44.1kHz -> 48kHz)
        - Bit depth changes (e.g., 16-bit -> 24-bit)
        - Channel count changes (stereo <-> mono)
        - Combinations of the above

        Args:
            input_data: Input audio data as bytes
            input_packet_count: Number of packets in input data
            output_packet_count: Expected output packets (auto-calculated if None)

        Returns:
            Converted audio data as bytes

        Raises:
            AudioConverterError: If conversion fails

        Example:

            # Convert 44.1kHz to 48kHz
            source_format = AudioFormat(44100.0, 'lpcm', channels_per_frame=2, bits_per_channel=16)
            dest_format = AudioFormat(48000.0, 'lpcm', channels_per_frame=2, bits_per_channel=16)

            with AudioConverter(source_format, dest_format) as converter:
                # Read input data
                with AudioFile("input_44100.wav") as af:
                    input_data, packet_count = af.read_packets(0, 999999999)

                # Convert
                output_data = converter.convert_with_callback(input_data, packet_count)

                # Write output
                with ExtendedAudioFile.create("output_48000.wav", 'WAVE', dest_format) as out:
                    num_frames = len(output_data) // dest_format.bytes_per_frame
                    out.write(num_frames, output_data)
        """
        if input_packet_count <= 0:
            raise ValueError(
                f"input_packet_count must be positive, got {input_packet_count}"
            )
        if output_packet_count is not None and output_packet_count <= 0:
            raise ValueError(
                f"output_packet_count must be positive, got {output_packet_count}"
            )
        if not isinstance(input_data, (bytes, bytearray)):
            raise TypeError(
                f"input_data must be bytes or bytearray, got {type(input_data).__name__}"
            )
        if len(input_data) == 0:
            raise ValueError("input_data cannot be empty")

        self._ensure_not_disposed()

        # Auto-calculate output packet count if not provided
        if output_packet_count is None:
            # Estimate based on sample rate ratio
            rate_ratio = self._dest_format.sample_rate / self._source_format.sample_rate
            output_packet_count = int(
                input_packet_count * rate_ratio * 1.1
            )  # 10% extra

        try:
            output_data, actual_packets = capi.audio_converter_fill_complex_buffer(
                self.object_id,
                input_data,
                input_packet_count,
                output_packet_count,
                self._source_format.to_dict(),
            )
            return output_data
        except Exception as e:
            raise AudioConverterError(f"Failed to convert audio: {e}") from e

    def get_property(self, property_id: int) -> bytes:
        """Get a property from the converter

        Args:
            property_id: Property ID

        Returns:
            Property data as bytes

        Raises:
            AudioConverterError: If getting property fails
        """
        self._ensure_not_disposed()
        try:
            return capi.audio_converter_get_property(self.object_id, property_id)
        except Exception as e:
            raise AudioConverterError(f"Failed to get property: {e}") from e

    def set_property(self, property_id: int, data: bytes) -> None:
        """Set a property on the converter

        Args:
            property_id: Property ID (from capi.get_audio_converter_property_*())
            data: Property data as bytes (use struct.pack for binary encoding)

        Raises:
            AudioConverterError: If setting property fails

        Example:

            import struct
            import coremusic as cm

            converter = AudioConverter(source_fmt, dest_fmt)

            # Set bitrate to 128 kbps (requires UInt32)
            bitrate_prop = cm.capi.get_audio_converter_property_bit_rate()
            converter.set_property(bitrate_prop, struct.pack('<I', 128000))

            # Set quality (requires UInt32, 0=lowest, 127=highest)
            quality_prop = cm.capi.get_audio_converter_property_quality()
            converter.set_property(quality_prop, struct.pack('<I', 127))
        """
        self._ensure_not_disposed()
        try:
            capi.audio_converter_set_property(self.object_id, property_id, data)
        except Exception as e:
            raise AudioConverterError(f"Failed to set property: {e}") from e

    def reset(self) -> None:
        """Reset the converter to its initial state"""
        self._ensure_not_disposed()
        try:
            capi.audio_converter_reset(self.object_id)
        except Exception as e:
            raise AudioConverterError(f"Failed to reset converter: {e}") from e

    def dispose(self) -> None:
        """Dispose of the audio converter"""
        if not self.is_disposed:
            try:
                capi.audio_converter_dispose(self.object_id)
            except FRAMEWORK_ERRORS:
                pass  # Best effort cleanup
            finally:
                super().dispose()

    def __enter__(self) -> AudioConverter:
        """Enter context manager"""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Exit context manager and dispose"""
        self.dispose()

    def __repr__(self) -> str:
        return f"AudioConverter({self._source_format} -> {self._dest_format})"


class ExtendedAudioFile(capi.CoreAudioObject):
    """Extended audio file with automatic format conversion

    Provides high-level file I/O with automatic format conversion.
    Easier to use than AudioFile for common operations.
    """

    def __init__(self, path: str | Path):
        """Create an ExtendedAudioFile

        Args:
            path: Path to audio file

        Note:
            File is not opened automatically. Call open() or use as context manager.
        """
        super().__init__()
        self._path = str(path)
        self._is_open = False
        self._file_format: AudioFormat | None = None
        self._client_format: AudioFormat | None = None

    def open(self) -> ExtendedAudioFile:
        """Open the audio file for reading

        Returns:
            Self for method chaining

        Raises:
            AudioFileError: If opening fails
        """
        self._ensure_not_disposed()
        if not self._is_open:
            try:
                file_id = capi.extended_audio_file_open_url(self._path)
                self._set_object_id(file_id)
                self._is_open = True
            except Exception as e:
                raise AudioFileError(f"Failed to open file {self._path}: {e}") from e
        return self

    @classmethod
    def create(
        cls, path: str | Path, file_type: int, format: AudioFormat
    ) -> ExtendedAudioFile:
        """Create a new audio file for writing

        Args:
            path: Path for new file
            file_type: Audio file type (e.g., kAudioFileWAVEType)
            format: Audio format for the file

        Returns:
            Opened ExtendedAudioFile instance

        Raises:
            AudioFileError: If creation fails
        """
        file = cls(path)
        try:
            file_id = capi.extended_audio_file_create_with_url(  # type: ignore[call-arg]
                str(path), file_type, format.to_dict()
            )
            file._set_object_id(file_id)
            file._is_open = True
            file._file_format = format
            return file
        except Exception as e:
            raise AudioFileError(f"Failed to create file {path}: {e}") from e

    def close(self) -> None:
        """Close the audio file"""
        if self._is_open:
            try:
                capi.extended_audio_file_dispose(self.object_id)
            except Exception as e:
                raise AudioFileError(f"Failed to close file: {e}") from e
            finally:
                self._is_open = False
                self.dispose()

    def __enter__(self) -> ExtendedAudioFile:
        if not self._is_open:
            self.open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    @property
    def file_format(self) -> AudioFormat:
        """Get the file's native audio format

        Returns:
            File's audio format

        Raises:
            AudioFileError: If getting format fails
        """
        self._ensure_not_disposed()
        if not self._is_open:
            self.open()

        if self._file_format is None:
            try:
                format_data = capi.extended_audio_file_get_property(
                    self.object_id,
                    capi.get_extended_audio_file_property_file_data_format(),
                )
                self._file_format = AudioFormat.from_asbd_bytes(format_data)
            except Exception as e:
                raise AudioFileError(f"Failed to get file format: {e}") from e

        return self._file_format

    @property
    def client_format(self) -> AudioFormat | None:
        """Get the client audio format (for automatic conversion)

        Returns:
            Client audio format or None if not set
        """
        return self._client_format

    @client_format.setter
    def client_format(self, format: AudioFormat) -> None:
        """Set the client audio format for automatic conversion

        Args:
            format: Desired audio format for read/write operations

        Raises:
            AudioFileError: If setting format fails
        """
        self._ensure_not_disposed()
        if not self._is_open:
            self.open()

        try:
            format_bytes = struct.pack(
                "<dLLLLLLLL",
                format.sample_rate,
                capi.fourchar_to_int(format.format_id),
                format.format_flags,
                format.bytes_per_packet,
                format.frames_per_packet,
                format.bytes_per_frame,
                format.channels_per_frame,
                format.bits_per_channel,
                0,  # reserved
            )
            capi.extended_audio_file_set_property(
                self.object_id,
                capi.get_extended_audio_file_property_client_data_format(),
                format_bytes,
            )
            self._client_format = format
        except Exception as e:
            raise AudioFileError(f"Failed to set client format: {e}") from e

    def read(self, num_frames: int) -> tuple[bytes, int]:
        """Read audio frames from the file

        Automatically converts to client format if set.

        Args:
            num_frames: Number of frames to read (must be positive)

        Returns:
            Tuple of (audio_data_bytes, frames_read)

        Raises:
            ValueError: If num_frames <= 0
            AudioFileError: If reading fails
        """
        if num_frames <= 0:
            raise ValueError(f"num_frames must be positive, got {num_frames}")

        self._ensure_not_disposed()
        if not self._is_open:
            self.open()

        try:
            return capi.extended_audio_file_read(self.object_id, num_frames)
        except Exception as e:
            raise AudioFileError(f"Failed to read frames: {e}") from e

    def write(self, num_frames: int, audio_data: bytes) -> None:
        """Write audio frames to the file

        Automatically converts from client format if set.

        Args:
            num_frames: Number of frames to write
            audio_data: Audio data bytes (raw PCM samples)

        Raises:
            AudioFileError: If writing fails

        Example::

            import struct
            from coremusic.audio import AudioFormat, ExtendedAudioFile

            # Create output file for stereo 16-bit PCM
            file_format = AudioFormat(
                sample_rate=44100.0,
                format_id='lpcm',
                channels_per_frame=2,
                bits_per_channel=16
            )

            with ExtendedAudioFile.create("output.wav", 'WAVE', file_format) as out_file:
                # Generate 1 second of 440Hz sine wave (stereo)
                samples = []
                for i in range(44100):
                    value = int(32767 * 0.5 * (i % 100) / 100)  # Simple sawtooth
                    samples.extend([value, value])  # Stereo

                audio_data = struct.pack(f'<{len(samples)}h', *samples)
                out_file.write(num_frames=44100, audio_data=audio_data)
        """
        if num_frames <= 0:
            raise ValueError(f"num_frames must be positive, got {num_frames}")
        if not isinstance(audio_data, (bytes, bytearray)):
            raise TypeError(
                f"audio_data must be bytes or bytearray, got {type(audio_data).__name__}"
            )
        if len(audio_data) == 0:
            raise ValueError("audio_data cannot be empty")

        self._ensure_not_disposed()
        if not self._is_open:
            raise AudioFileError("File not open")

        # The buffer layout matches the client format when one is set (the PCM
        # feed for encoding), otherwise the file's own format. Passing the right
        # channel count keeps mono/multichannel writes from being mislabeled.
        if self._client_format is not None:
            channels = self._client_format.channels_per_frame
        elif self._file_format is not None:
            channels = self._file_format.channels_per_frame
        else:
            channels = 2

        try:
            capi.extended_audio_file_write(
                self.object_id, num_frames, audio_data, channels
            )
        except Exception as e:
            raise AudioFileError(f"Failed to write frames: {e}") from e

    def set_encode_bitrate(self, bitrate: int) -> None:
        """Set the target encode bitrate (bits/sec) for a compressed output file.

        Applies the bitrate to the ExtAudioFile's internal AudioConverter, then
        resets the converter config so the change takes effect. Must be called
        after the client (PCM feed) format is set and before the first write.

        The bitrate behaves as an average/target: CoreAudio's AAC encoder may
        use fewer bits on simpler material. It is only meaningful for lossy
        codecs (AAC); lossless codecs (ALAC/FLAC) reject it.

        Args:
            bitrate: Target bitrate in bits per second (e.g. 128000).

        Raises:
            ValueError: If bitrate is not a positive integer.
            AudioFileError: If the codec rejects the bitrate.
        """
        if not isinstance(bitrate, int) or bitrate <= 0:
            raise ValueError(f"bitrate must be a positive integer, got {bitrate!r}")

        self._ensure_not_disposed()
        if not self._is_open:
            raise AudioFileError("File not open")

        from ..constants import AudioConverterProperty

        try:
            converter_data = capi.extended_audio_file_get_property(
                self.object_id,
                capi.get_extended_audio_file_property_audio_converter(),
            )
            converter_id = struct.unpack("<q", converter_data[:8])[0]
            capi.audio_converter_set_property(
                converter_id,
                int(AudioConverterProperty.BIT_RATE),
                struct.pack("<I", bitrate),
            )
            # Setting ConverterConfig to NULL makes ExtAudioFile re-read the
            # converter's settings, so the new bitrate is picked up on write.
            capi.extended_audio_file_set_property(
                self.object_id,
                capi.get_extended_audio_file_property_converter_config(),
                b"\x00" * 8,
            )
        except Exception as e:
            raise AudioFileError(f"Failed to set encode bitrate: {e}") from e

    @property
    def frame_count(self) -> int:
        """Get the total number of frames in the file.

        Returns:
            Total frame count

        Raises:
            AudioFileError: If getting frame count fails
        """
        self._ensure_not_disposed()
        if not self._is_open:
            self.open()

        try:
            data = capi.extended_audio_file_get_property(
                self.object_id,
                capi.get_extended_audio_file_property_file_length_frames(),
            )
            if len(data) >= 8:
                count: int = struct.unpack("<q", data[:8])[0]
                return count
            raise AudioFileError("Invalid frame count data")
        except Exception as e:
            if isinstance(e, AudioFileError):
                raise
            raise AudioFileError(f"Failed to get frame count: {e}") from e

    def __repr__(self) -> str:
        status = "open" if self._is_open else "closed"
        return f"ExtendedAudioFile({self._path}, {status})"

    def dispose(self) -> None:
        """Dispose of the extended audio file"""
        if not self.is_disposed:
            if self._is_open:
                try:
                    capi.extended_audio_file_dispose(self.object_id)
                except FRAMEWORK_ERRORS:
                    pass  # Best effort cleanup
                finally:
                    self._is_open = False
            super().dispose()


class AudioBuffer(capi.CoreAudioObject):
    """Audio buffer for queue operations"""

    def __init__(self, queue_id: int, buffer_size: int):
        super().__init__()
        self._queue_id = queue_id
        self._buffer_size = buffer_size

    @property
    def buffer_size(self) -> int:
        return self._buffer_size

    def __repr__(self) -> str:
        return f"AudioBuffer(size={self._buffer_size})"


class AudioQueue(capi.CoreAudioObject):
    """Audio queue for buffered playback and recording"""

    def __init__(self, audio_format: AudioFormat):
        super().__init__()
        self._format = audio_format
        self._buffers: list[AudioBuffer] = []

    @classmethod
    def new_output(cls, audio_format: AudioFormat) -> AudioQueue:
        """Create a new output audio queue"""
        queue = cls(audio_format)
        try:
            queue_id = capi.audio_queue_new_output(audio_format.to_dict())
            queue._set_object_id(queue_id)
        except Exception as e:
            raise AudioQueueError(f"Failed to create output queue: {e}") from e
        return queue

    def allocate_buffer(self, buffer_size: int) -> AudioBuffer:
        """Allocate an audio buffer"""
        self._ensure_not_disposed()
        try:
            buffer_id = capi.audio_queue_allocate_buffer(self.object_id, buffer_size)
            buffer = AudioBuffer(self.object_id, buffer_size)
            buffer._set_object_id(buffer_id)
            self._buffers.append(buffer)
            return buffer
        except Exception as e:
            raise AudioQueueError(f"Failed to allocate buffer: {e}") from e

    def enqueue_buffer(self, buffer: AudioBuffer) -> None:
        """Enqueue an audio buffer"""
        self._ensure_not_disposed()
        try:
            capi.audio_queue_enqueue_buffer(self.object_id, buffer.object_id)
        except Exception as e:
            raise AudioQueueError(f"Failed to enqueue buffer: {e}") from e

    def start(self) -> None:
        """Start the audio queue"""
        self._ensure_not_disposed()
        try:
            capi.audio_queue_start(self.object_id)
        except Exception as e:
            raise AudioQueueError(f"Failed to start queue: {e}") from e

    def stop(self, immediate: bool = True) -> None:
        """Stop the audio queue"""
        self._ensure_not_disposed()
        try:
            capi.audio_queue_stop(self.object_id, immediate)
        except Exception as e:
            raise AudioQueueError(f"Failed to stop queue: {e}") from e

    def __repr__(self) -> str:
        if self.is_disposed:
            return "AudioQueue(disposed)"
        return f"AudioQueue({self._format.sample_rate}Hz, {self._format.channels_per_frame}ch, buffers={len(self._buffers)})"

    def dispose(self, immediate: bool = True) -> None:
        """Dispose of the audio queue"""
        if not self.is_disposed:
            try:
                capi.audio_queue_dispose(self.object_id, immediate)
            except Exception as e:
                raise AudioQueueError(f"Failed to dispose queue: {e}") from e
            finally:
                # Clear buffer references and call base dispose
                self._buffers.clear()
                super().dispose()
