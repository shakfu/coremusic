cimport cython
from libc.math cimport fabs, log10, sqrt
from libc.stdint cimport uintptr_t
from libc.stdlib cimport calloc, free, malloc
from libc.string cimport memcpy, memset

from . cimport audiotoolbox as at
from . cimport coreaudio as ca
from . cimport coreaudiotypes as ct
from . cimport corefoundation as cf
from . cimport coremidi as cm

# Import os_status for error translation

# Import logging for structured error logging
from . import log, os_status

logger = log.config(__name__)

# Buffer size constants
DEF STRING_BUFFER_SIZE = 256  # Buffer size for CFString conversions and component names

# Forward declare Link module classes for integration
cdef extern from *:
    """
    // Forward declarations for Link integration
    """
    pass

# We'll use Python imports at runtime for Link integration


# Helper function to format OSStatus errors
cdef str format_osstatus_error(cf.OSStatus status, str operation):
    """Format OSStatus error with human-readable translation, suggestion, and logging"""
    error_str = os_status.os_status_to_string(status)
    suggestion = os_status.get_error_suggestion(status)

    if operation:
        message = f"{operation} failed: {error_str}"
    else:
        message = f"Operation failed: {error_str}"

    if suggestion:
        message += f". {suggestion}"

    # Log the error with structured information
    logger.error(
        f"OSStatus error in {operation}: {error_str}",
        extra={
            'status_code': status,
            'operation': operation,
            'suggestion': suggestion
        }
    )

    return message


# ============================================================================
# Helper Functions for Common Patterns
# ============================================================================

# AudioStreamBasicDescription Conversion Helpers
cdef void dict_to_asbd(dict format_dict, at.AudioStreamBasicDescription* asbd) noexcept:
    """Convert a Python dict to AudioStreamBasicDescription struct.

    This helper centralizes the common pattern of converting format dictionaries
    to AudioStreamBasicDescription structs, reducing code duplication.

    Args:
        format_dict: Dictionary with format keys (sample_rate, format_id, etc.)
        asbd: Pointer to AudioStreamBasicDescription struct to fill
    """
    asbd.mSampleRate = format_dict.get('sample_rate', 44100.0)
    asbd.mFormatID = format_dict.get('format_id', ca.kAudioFormatLinearPCM)
    asbd.mFormatFlags = format_dict.get('format_flags',
        ca.kLinearPCMFormatFlagIsSignedInteger | ca.kLinearPCMFormatFlagIsPacked)
    asbd.mBytesPerPacket = format_dict.get('bytes_per_packet', 4)
    asbd.mFramesPerPacket = format_dict.get('frames_per_packet', 1)
    asbd.mBytesPerFrame = format_dict.get('bytes_per_frame', 4)
    asbd.mChannelsPerFrame = format_dict.get('channels_per_frame', 2)
    asbd.mBitsPerChannel = format_dict.get('bits_per_channel', 16)
    asbd.mReserved = 0


cdef dict asbd_to_dict(at.AudioStreamBasicDescription* asbd):
    """Convert an AudioStreamBasicDescription struct to Python dict.

    This helper centralizes the common pattern of converting
    AudioStreamBasicDescription structs to Python dictionaries.

    Args:
        asbd: Pointer to AudioStreamBasicDescription struct

    Returns:
        Dictionary with all ASBD fields
    """
    return {
        'sample_rate': asbd.mSampleRate,
        'format_id': asbd.mFormatID,
        'format_flags': asbd.mFormatFlags,
        'bytes_per_packet': asbd.mBytesPerPacket,
        'frames_per_packet': asbd.mFramesPerPacket,
        'bytes_per_frame': asbd.mBytesPerFrame,
        'channels_per_frame': asbd.mChannelsPerFrame,
        'bits_per_channel': asbd.mBitsPerChannel,
        'reserved': asbd.mReserved
    }


# CFStringRef Conversion Helpers
cdef str cfstring_to_str(cf.CFStringRef string_ref):
    """Convert a CFStringRef to Python string.

    This helper centralizes CFString extraction, handling both short and long strings.
    The caller is responsible for releasing the CFStringRef if needed.

    Args:
        string_ref: CFStringRef to convert

    Returns:
        Python string, or empty string if conversion fails
    """
    if string_ref == <cf.CFStringRef>0:
        return ""

    cdef char buffer[STRING_BUFFER_SIZE]
    cdef str result
    cdef cf.CFIndex length
    cdef cf.CFIndex max_size
    cdef char* large_buffer

    # Try small buffer first (common case)
    if cf.CFStringGetCString(string_ref, buffer, sizeof(buffer), cf.kCFStringEncodingUTF8):
        return buffer.decode('utf-8')

    # Fallback: allocate larger buffer for long strings
    length = cf.CFStringGetLength(string_ref)
    max_size = cf.CFStringGetMaximumSizeForEncoding(length, cf.kCFStringEncodingUTF8)
    large_buffer = <char*>malloc(max_size + 1)

    if large_buffer == <char*>0:
        return ""

    try:
        if cf.CFStringGetCString(string_ref, large_buffer, max_size + 1, cf.kCFStringEncodingUTF8):
            result = large_buffer.decode('utf-8')
            return result
        return ""
    finally:
        free(large_buffer)


cdef cf.CFStringRef str_to_cfstring(str py_string):
    """Convert a Python string to CFStringRef.

    IMPORTANT: The caller is responsible for releasing the returned CFStringRef
    using cf.CFRelease() when done.

    Args:
        py_string: Python string to convert

    Returns:
        CFStringRef (must be released by caller), or NULL on failure
    """
    cdef bytes string_bytes = py_string.encode('utf-8')
    return cf.CFStringCreateWithCString(
        cf.kCFAllocatorDefault,
        string_bytes,
        cf.kCFStringEncodingUTF8
    )


# AudioObjectPropertyAddress Helper
cdef void init_property_address(
    ca.AudioObjectPropertyAddress* address,
    cf.UInt32 selector,
    cf.UInt32 scope,
    cf.UInt32 element
) noexcept:
    """Initialize an AudioObjectPropertyAddress struct.

    This helper reduces boilerplate for property address setup.

    Args:
        address: Pointer to address struct to initialize
        selector: Property selector (e.g., kAudioHardwarePropertyDevices)
        scope: Property scope (0 = kAudioObjectPropertyScopeGlobal)
        element: Property element (0 = kAudioObjectPropertyElementMain)
    """
    address.mSelector = selector
    address.mScope = scope
    address.mElement = element


def fourchar_to_int(code: str) -> int:
   """Convert fourcc chars to an int

   >>> fourchar_to_int('TEXT')
   1413830740
   """
   assert len(code) == 4, "should be four characters only"
   return ((ord(code[0]) << 24) | (ord(code[1]) << 16) |
           (ord(code[2]) << 8)  | ord(code[3]))

def int_to_fourchar(n: int) -> str:
    """convert int to fourcc 4 chars

    >>> int_to_fourchar(1413830740)
    'TEXT'
    """
    return (
          chr((n >> 24) & 255)
        + chr((n >> 16) & 255)
        + chr((n >> 8) & 255)
        + chr((n & 255))
    )

def audio_object_show(int object_id):
    """Show an AudioObject"""
    ca.AudioObjectShow(object_id)

def audio_hardware_unload() -> int:
    """Unload the audio hardware"""
    return ca.AudioHardwareUnload()


def audio_hardware_destroy_aggregate_device(int in_device_id) -> int:
    """Destroy an audio hardware aggregate device"""
    return ca.AudioHardwareDestroyAggregateDevice(in_device_id)


# Audio Hardware Device Functions
def audio_object_get_property_data(int object_id, int property_selector, int scope, int element):
    """Get property data from an AudioObject

    WARNING: For string properties (like device names), use audio_object_get_property_string instead.
    This function returns raw bytes which may be a CFStringRef pointer for string properties.
    """
    cdef ca.AudioObjectPropertyAddress address
    cdef cf.UInt32 data_size = 0
    cdef cf.OSStatus status
    cdef char* buffer
    cdef bytes result

    init_property_address(&address, property_selector, scope, element)

    # Get the data size
    status = ca.AudioObjectGetPropertyDataSize(object_id, &address, 0, <void*>0, &data_size)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioObjectGetPropertyDataSize"))

    if data_size == 0:
        return b''

    # Allocate buffer
    buffer = <char*>malloc(data_size)
    if buffer == <char*>0:
        raise MemoryError("Failed to allocate buffer")

    try:
        status = ca.AudioObjectGetPropertyData(object_id, &address, 0, <void*>0, &data_size, buffer)
        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "AudioObjectGetPropertyData"))

        # Copy to Python bytes object
        result = buffer[:data_size]
        return result
    finally:
        free(buffer)


def audio_object_set_property_data(int object_id, int property_selector, int scope, int element, bytes data):
    """Set property data on an AudioObject

    Args:
        object_id: The AudioObjectID
        property_selector: The property selector (e.g., kAudioDevicePropertyVolumeScalar)
        scope: The property scope (e.g., kAudioObjectPropertyScopeOutput)
        element: The property element (0 for main/master)
        data: The raw bytes data to set

    Raises:
        RuntimeError: If setting the property fails
    """
    cdef ca.AudioObjectPropertyAddress address
    cdef cf.OSStatus status

    init_property_address(&address, property_selector, scope, element)

    status = ca.AudioObjectSetPropertyData(object_id, &address, 0, <void*>0, len(data), <const void*><char*>data)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioObjectSetPropertyData"))


def audio_object_is_property_settable(int object_id, int property_selector, int scope, int element) -> bool:
    """Check if a property is settable on an AudioObject

    Args:
        object_id: The AudioObjectID
        property_selector: The property selector
        scope: The property scope
        element: The property element

    Returns:
        True if the property is settable, False otherwise
    """
    cdef ca.AudioObjectPropertyAddress address
    cdef cf.OSStatus status
    cdef cf.Boolean is_settable = 0

    init_property_address(&address, property_selector, scope, element)

    status = ca.AudioObjectIsPropertySettable(object_id, &address, &is_settable)
    if status != 0:
        return False

    return bool(is_settable)


def audio_object_get_property_string(int object_id, int property_selector, int scope, int element):
    """Get a string property from an AudioObject

    This properly handles CFStringRef properties by dereferencing the pointer
    and extracting the actual string content using CoreFoundation APIs.
    """
    cdef ca.AudioObjectPropertyAddress address
    cdef cf.UInt32 data_size = sizeof(cf.CFStringRef)
    cdef cf.OSStatus status
    cdef cf.CFStringRef string_ref

    init_property_address(&address, property_selector, scope, element)

    # Get the CFStringRef
    status = ca.AudioObjectGetPropertyData(object_id, &address, 0, <void*>0, &data_size, &string_ref)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioObjectGetPropertyData"))

    # Use helper to convert CFString to Python string (returns str, encode to bytes for compatibility)
    cdef str result_str = cfstring_to_str(string_ref)
    return result_str.encode('utf-8') if result_str else b''


def audio_hardware_get_devices() -> list:
    """Get list of all audio device IDs"""
    cdef ca.AudioObjectPropertyAddress address
    cdef cf.UInt32 data_size = 0
    cdef cf.OSStatus status
    cdef ca.AudioObjectID* device_ids
    cdef int device_count
    cdef list devices = []

    init_property_address(
        &address,
        ca.kAudioHardwarePropertyDevices,
        ca.kAudioObjectPropertyScopeGlobal,
        ca.kAudioObjectPropertyElementMain
    )

    # Get the data size
    status = ca.AudioObjectGetPropertyDataSize(ca.kAudioObjectSystemObject, &address, 0, NULL, &data_size)
    if status != 0:
        return []

    device_count = data_size // sizeof(ca.AudioObjectID)
    if device_count == 0:
        return []

    # Allocate buffer
    device_ids = <ca.AudioObjectID*>malloc(data_size)
    if device_ids == NULL:
        return []

    try:
        status = ca.AudioObjectGetPropertyData(ca.kAudioObjectSystemObject, &address, 0, NULL, &data_size, device_ids)
        if status == 0:
            for i in range(device_count):
                devices.append(device_ids[i])
    finally:
        free(device_ids)

    return devices


def audio_hardware_get_default_output_device() -> int:
    """Get the default output device ID"""
    cdef ca.AudioObjectPropertyAddress address
    cdef cf.UInt32 data_size = sizeof(ca.AudioObjectID)
    cdef ca.AudioObjectID device_id = 0
    cdef cf.OSStatus status

    init_property_address(
        &address,
        ca.kAudioHardwarePropertyDefaultOutputDevice,
        ca.kAudioObjectPropertyScopeGlobal,
        ca.kAudioObjectPropertyElementMain
    )

    status = ca.AudioObjectGetPropertyData(ca.kAudioObjectSystemObject, &address, 0, NULL, &data_size, &device_id)
    if status != 0:
        return 0

    return device_id


def audio_hardware_get_default_input_device() -> int:
    """Get the default input device ID"""
    cdef ca.AudioObjectPropertyAddress address
    cdef cf.UInt32 data_size = sizeof(ca.AudioObjectID)
    cdef ca.AudioObjectID device_id = 0
    cdef cf.OSStatus status

    init_property_address(
        &address,
        ca.kAudioHardwarePropertyDefaultInputDevice,
        ca.kAudioObjectPropertyScopeGlobal,
        ca.kAudioObjectPropertyElementMain
    )

    status = ca.AudioObjectGetPropertyData(ca.kAudioObjectSystemObject, &address, 0, NULL, &data_size, &device_id)
    if status != 0:
        return 0

    return device_id


# Audio File Functions
def audio_file_open_url(str file_path, int permissions=1, int file_type_hint=0):
    """Open an audio file at the given path"""
    cdef at.AudioFileID audio_file
    cdef cf.CFURLRef url_ref
    cdef bytes path_bytes = file_path.encode('utf-8')

    url_ref = cf.CFURLCreateFromFileSystemRepresentation(
        cf.kCFAllocatorDefault,
        <const cf.UInt8*>path_bytes,
        len(path_bytes),
        False
    )

    if not url_ref:
        raise ValueError("Could not create URL from file path")

    cdef cf.OSStatus status = at.AudioFileOpenURL(
        url_ref,
        <at.AudioFilePermissions>permissions,
        <at.AudioFileTypeID>file_type_hint,
        &audio_file
    )

    cf.CFRelease(url_ref)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioFileOpenURL"))

    return <long>audio_file


def audio_file_close(long audio_file_id):
    """Close an audio file"""
    cdef at.AudioFileID audio_file = <at.AudioFileID>audio_file_id
    cdef cf.OSStatus status = at.AudioFileClose(audio_file)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioFileClose"))
    return status


def audio_file_get_property(long audio_file_id, int property_id):
    """Get a property from an audio file"""
    cdef at.AudioFileID audio_file = <at.AudioFileID>audio_file_id
    cdef cf.UInt32 data_size = 0
    cdef cf.UInt32 writable = 0

    # Get the size of the property data
    cdef cf.OSStatus status = at.AudioFileGetPropertyInfo(
        audio_file,
        <at.AudioFilePropertyID>property_id,
        &data_size,
        &writable
    )

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioFileGetPropertyInfo"))

    # Allocate buffer and get the property data
    cdef char* buffer = <char*>malloc(data_size)
    if not buffer:
        raise MemoryError("Could not allocate buffer for property data")

    try:
        status = at.AudioFileGetProperty(
            audio_file,
            <at.AudioFilePropertyID>property_id,
            &data_size,
            buffer
        )

        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "AudioFileGetProperty"))

        # Return the data as bytes
        return buffer[:data_size]

    finally:
        free(buffer)


def audio_file_set_property(long audio_file_id, int property_id, bytes data):
    """Set a property on an audio file.

    The file must have been opened with write permissions.
    """
    cdef at.AudioFileID audio_file = <at.AudioFileID>audio_file_id
    cdef cf.UInt32 data_size = <cf.UInt32>len(data)
    cdef const char* buf = data

    cdef cf.OSStatus status = at.AudioFileSetProperty(
        audio_file,
        <at.AudioFilePropertyID>property_id,
        data_size,
        buf
    )

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioFileSetProperty"))


cdef str _cfstring_to_str(cf.CFStringRef cf_str):
    """Convert a CFStringRef to a Python string."""
    cdef const char* c_str = cf.CFStringGetCStringPtr(cf_str, cf.kCFStringEncodingUTF8)
    if c_str != NULL:
        return c_str.decode("utf-8")

    # Fallback: CFStringGetCStringPtr can return NULL for certain encodings
    cdef cf.CFIndex length = cf.CFStringGetLength(cf_str)
    cdef cf.CFIndex max_size = cf.CFStringGetMaximumSizeForEncoding(length, cf.kCFStringEncodingUTF8) + 1
    cdef char* buffer = <char*>malloc(max_size)
    if not buffer:
        raise MemoryError("Could not allocate buffer for CFString")
    try:
        if cf.CFStringGetCString(cf_str, buffer, max_size, cf.kCFStringEncodingUTF8):
            return buffer.decode("utf-8")
        return ""
    finally:
        free(buffer)


cdef object _cftype_to_python(cf.CFTypeRef value):
    """Convert a CFTypeRef to a Python object based on its type."""
    cdef cf.CFTypeID type_id = cf.CFGetTypeID(value)
    cdef cf.Float64 float_val
    cdef cf.SInt64 int_val

    if type_id == cf.CFStringGetTypeID():
        return _cfstring_to_str(<cf.CFStringRef>value)
    elif type_id == cf.CFNumberGetTypeID():
        # Try float first, fall back to integer
        if cf.CFNumberGetValue(<cf.CFNumberRef>value, cf.kCFNumberFloat64Type, &float_val):
            if float_val == <cf.SInt64>float_val:
                return <cf.SInt64>float_val
            return float_val
        if cf.CFNumberGetValue(<cf.CFNumberRef>value, cf.kCFNumberSInt64Type, &int_val):
            return int_val
        return 0
    elif type_id == cf.CFDataGetTypeID():
        data_ref = <cf.CFDataRef>value
        data_len = cf.CFDataGetLength(data_ref)
        data_ptr = cf.CFDataGetBytePtr(data_ref)
        return data_ptr[:data_len]
    else:
        return None


def audio_file_read_info_dictionary(long audio_file_id):
    """Read the info dictionary from an audio file.

    Returns a Python dict with string keys and string/number/bytes values,
    or None if the property is not available.
    """
    cdef at.AudioFileID audio_file = <at.AudioFileID>audio_file_id
    cdef cf.CFDictionaryRef cf_dict = NULL
    cdef cf.UInt32 data_size = sizeof(cf.CFDictionaryRef)
    cdef cf.CFIndex count
    cdef const void** keys = NULL
    cdef const void** values = NULL

    cdef cf.OSStatus status = at.AudioFileGetProperty(
        audio_file,
        at.kAudioFilePropertyInfoDictionary,
        &data_size,
        &cf_dict
    )

    if status != 0 or cf_dict == NULL:
        return None

    try:
        count = cf.CFDictionaryGetCount(cf_dict)
        if count == 0:
            return {}

        keys = <const void**>malloc(count * sizeof(void*))
        values = <const void**>malloc(count * sizeof(void*))
        if not keys or not values:
            free(keys)
            free(values)
            raise MemoryError("Could not allocate buffers for dictionary")

        try:
            cf.CFDictionaryGetKeysAndValues(cf_dict, keys, values)
            result = {}
            for i in range(count):
                key = _cfstring_to_str(<cf.CFStringRef>keys[i])
                val = _cftype_to_python(<cf.CFTypeRef>values[i])
                if val is not None:
                    result[key] = val
            return result
        finally:
            free(keys)
            free(values)
    finally:
        cf.CFRelease(<cf.CFTypeRef>cf_dict)


def audio_file_write_info_dictionary(long audio_file_id, dict metadata):
    """Write an info dictionary to an audio file.

    The file must have been opened with write permissions.
    Keys and values should be strings or numbers.
    """
    cdef at.AudioFileID audio_file = <at.AudioFileID>audio_file_id
    cdef cf.CFStringRef cf_key
    cdef cf.CFStringRef cf_str_val
    cdef cf.CFNumberRef cf_num_val
    cdef cf.Float64 float_val
    cdef cf.SInt64 int_val
    cdef cf.UInt32 data_size = sizeof(cf.CFDictionaryRef)
    cdef cf.OSStatus status

    cdef cf.CFMutableDictionaryRef cf_dict = cf.CFDictionaryCreateMutable(
        cf.kCFAllocatorDefault,
        <cf.CFIndex>len(metadata),
        &cf.kCFTypeDictionaryKeyCallBacks,
        &cf.kCFTypeDictionaryValueCallBacks
    )
    if cf_dict == NULL:
        raise MemoryError("Could not create CFDictionary")

    # Track CF objects that need releasing
    cdef list to_release = []

    try:
        for key, value in metadata.items():
            key_bytes = str(key).encode("utf-8")
            cf_key = cf.CFStringCreateWithCString(
                cf.kCFAllocatorDefault, key_bytes, cf.kCFStringEncodingUTF8
            )
            to_release.append(<unsigned long>cf_key)

            if isinstance(value, str):
                val_bytes = value.encode("utf-8")
                cf_str_val = cf.CFStringCreateWithCString(
                    cf.kCFAllocatorDefault, val_bytes, cf.kCFStringEncodingUTF8
                )
                to_release.append(<unsigned long>cf_str_val)
                cf.CFDictionarySetValue(cf_dict, <const void*>cf_key, <const void*>cf_str_val)
            elif isinstance(value, float):
                float_val = value
                cf_num_val = cf.CFNumberCreate(
                    cf.kCFAllocatorDefault, cf.kCFNumberFloat64Type, &float_val
                )
                to_release.append(<unsigned long>cf_num_val)
                cf.CFDictionarySetValue(cf_dict, <const void*>cf_key, <const void*>cf_num_val)
            elif isinstance(value, int):
                int_val = value
                cf_num_val = cf.CFNumberCreate(
                    cf.kCFAllocatorDefault, cf.kCFNumberSInt64Type, &int_val
                )
                to_release.append(<unsigned long>cf_num_val)
                cf.CFDictionarySetValue(cf_dict, <const void*>cf_key, <const void*>cf_num_val)
            else:
                # Skip unsupported types
                continue

        status = at.AudioFileSetProperty(
            audio_file,
            at.kAudioFilePropertyInfoDictionary,
            data_size,
            &cf_dict
        )

        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "AudioFileSetProperty (InfoDictionary)"))

    finally:
        for ptr in to_release:
            cf.CFRelease(<cf.CFTypeRef><unsigned long>ptr)
        cf.CFRelease(<cf.CFTypeRef>cf_dict)


def audio_file_read_packets(long audio_file_id, long start_packet, int num_packets):
    """Read packets from an audio file"""
    cdef at.AudioFileID audio_file = <at.AudioFileID>audio_file_id
    cdef cf.UInt32 num_bytes = 0
    cdef cf.UInt32 packet_count = <cf.UInt32>num_packets

    # First get the maximum packet size to determine buffer size
    cdef cf.UInt32 max_packet_size = 0
    cdef cf.UInt32 prop_size = sizeof(cf.UInt32)

    cdef cf.OSStatus status = at.AudioFileGetProperty(
        audio_file,
        at.kAudioFilePropertyMaximumPacketSize,
        &prop_size,
        &max_packet_size
    )

    if status != 0:
        raise RuntimeError(f"Could not get maximum packet size: {status}")

    # Allocate buffer
    cdef cf.UInt32 buffer_size = max_packet_size * packet_count
    cdef char* buffer = <char*>malloc(buffer_size)
    if not buffer:
        raise MemoryError("Could not allocate buffer for packet data")

    try:
        num_bytes = buffer_size
        status = at.AudioFileReadPacketData(
            audio_file,
            False,  # don't use cache
            &num_bytes,
            NULL,   # no packet descriptions
            <cf.SInt64>start_packet,
            &packet_count,
            buffer
        )

        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "AudioFileReadPacketData"))

        return buffer[:num_bytes], packet_count

    finally:
        free(buffer)


@cython.boundscheck(False)
@cython.wraparound(False)
def audio_file_read_packets_into(long audio_file_id, long start_packet, int num_packets,
                                  char[::1] buffer not None):
    """Read packets from an audio file directly into a provided buffer (zero-copy).

    This is a high-performance variant of audio_file_read_packets() that reads
    directly into a caller-provided buffer, avoiding memory allocation and copying.

    Args:
        audio_file_id: AudioFile ID from audio_file_open_url()
        start_packet: Starting packet number
        num_packets: Number of packets to read
        buffer: Contiguous byte buffer (bytearray or numpy array) to read into.
                Must be large enough to hold the requested packets.

    Returns:
        Tuple of (bytes_read, packets_read) indicating actual data read.
        The data is written directly into the provided buffer.

    Raises:
        RuntimeError: If the read operation fails
        ValueError: If buffer is too small

    Example:
        >>> import numpy as np
        >>> file_id = audio_file_open_url("audio.wav")
        >>> # Pre-allocate buffer (e.g., 1MB)
        >>> buffer = bytearray(1024 * 1024)
        >>> bytes_read, packets_read = audio_file_read_packets_into(
        ...     file_id, 0, 10000, buffer)
        >>> # Data is now in buffer[:bytes_read]
        >>> audio_file_close(file_id)
    """
    cdef at.AudioFileID audio_file = <at.AudioFileID>audio_file_id
    cdef cf.UInt32 num_bytes = <cf.UInt32>buffer.shape[0]
    cdef cf.UInt32 packet_count = <cf.UInt32>num_packets
    cdef cf.OSStatus status

    # Validate buffer size by checking max packet size
    cdef cf.UInt32 max_packet_size = 0
    cdef cf.UInt32 prop_size = sizeof(cf.UInt32)

    status = at.AudioFileGetProperty(
        audio_file,
        at.kAudioFilePropertyMaximumPacketSize,
        &prop_size,
        &max_packet_size
    )

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioFileGetProperty (MaximumPacketSize)"))

    cdef cf.UInt32 required_size = max_packet_size * packet_count
    if <cf.UInt32>buffer.shape[0] < required_size:
        raise ValueError(
            f"Buffer too small: {buffer.shape[0]} bytes provided, "
            f"but {required_size} bytes required for {num_packets} packets "
            f"(max packet size: {max_packet_size})"
        )

    # Read directly into the provided buffer
    status = at.AudioFileReadPacketData(
        audio_file,
        False,  # don't use cache
        &num_bytes,
        NULL,   # no packet descriptions
        <cf.SInt64>start_packet,
        &packet_count,
        &buffer[0]
    )

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioFileReadPacketData"))

    return num_bytes, packet_count


# AudioFileStream Functions
# Dummy callback functions to avoid NULL pointer issues
cdef void dummy_property_listener(void* client_data, at.AudioFileStreamID stream,
                                 at.AudioFileStreamPropertyID property_id,
                                 at.AudioFileStreamPropertyFlags* flags) noexcept:
    """Dummy property listener callback"""
    pass

cdef void dummy_packets_callback(void* client_data, cf.UInt32 num_bytes,
                                cf.UInt32 num_packets, const void* input_data,
                                ct.AudioStreamPacketDescription* packet_descriptions) noexcept:
    """Dummy packets callback"""
    pass

def audio_file_stream_open(file_type_hint=0):
    """Open an AudioFileStream parser for streaming audio data"""
    cdef at.AudioFileStreamID stream_id

    cdef cf.OSStatus status = at.AudioFileStreamOpen(
        NULL,  # client data
        dummy_property_listener,  # property listener proc
        dummy_packets_callback,  # packets proc
        <at.AudioFileTypeID>file_type_hint,
        &stream_id
    )

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioFileStreamOpen"))

    return <long>stream_id


def audio_file_stream_close(long stream_id):
    """Close an AudioFileStream parser"""
    cdef at.AudioFileStreamID stream = <at.AudioFileStreamID>stream_id
    cdef cf.OSStatus status = at.AudioFileStreamClose(stream)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioFileStreamClose"))
    return status


def audio_file_stream_parse_bytes(long stream_id, bytes data, int flags=0):
    """Parse bytes through the AudioFileStream parser"""
    cdef at.AudioFileStreamID stream = <at.AudioFileStreamID>stream_id
    cdef char* data_ptr = <char*>data
    cdef cf.UInt32 data_size = len(data)

    cdef cf.OSStatus status = at.AudioFileStreamParseBytes(
        stream,
        data_size,
        <const void*>data_ptr,
        <at.AudioFileStreamParseFlags>flags
    )

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioFileStreamParseBytes"))

    return status


@cython.boundscheck(False)
@cython.wraparound(False)
def audio_file_stream_parse_buffer(long stream_id,
                                    const unsigned char[::1] data not None,
                                    int flags=0):
    """Parse buffer data through the AudioFileStream parser (zero-copy).

    This is a high-performance variant of audio_file_stream_parse_bytes() that
    accepts any buffer object (bytes, bytearray, numpy array, memoryview) without
    copying the data.

    Useful for streaming scenarios where:
    - Data arrives in chunks from network/file
    - Buffer pools are reused across multiple parse calls
    - Large buffers need to be parsed without copying

    Args:
        stream_id: AudioFileStream ID from audio_file_stream_open()
        data: Audio data as contiguous buffer (bytes, bytearray, numpy uint8 array)
        flags: Parse flags (default 0)

    Returns:
        OSStatus code (0 for success)

    Raises:
        RuntimeError: If parsing fails

    Example:
        >>> stream_id = audio_file_stream_open()
        >>> # Reusable buffer for streaming
        >>> buffer = bytearray(4096)
        >>> while chunk := read_from_network(buffer):
        ...     audio_file_stream_parse_buffer(stream_id, buffer[:len(chunk)])
        >>> audio_file_stream_close(stream_id)
    """
    cdef at.AudioFileStreamID stream = <at.AudioFileStreamID>stream_id
    cdef cf.UInt32 data_size = <cf.UInt32>data.shape[0]

    cdef cf.OSStatus status = at.AudioFileStreamParseBytes(
        stream,
        data_size,
        &data[0],
        <at.AudioFileStreamParseFlags>flags
    )

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioFileStreamParseBytes"))

    return status


def audio_file_stream_get_property(long stream_id, int property_id):
    """Get a property from an AudioFileStream parser"""
    cdef at.AudioFileStreamID stream = <at.AudioFileStreamID>stream_id
    cdef cf.UInt32 data_size = 0
    cdef cf.Boolean writable = 0

    # Get the size of the property data
    cdef cf.OSStatus status = at.AudioFileStreamGetPropertyInfo(
        stream,
        <at.AudioFileStreamPropertyID>property_id,
        &data_size,
        &writable
    )

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioFileStreamGetPropertyInfo"))

    # Allocate buffer and get the property data
    cdef char* buffer = <char*>malloc(data_size)
    if not buffer:
        raise MemoryError("Could not allocate memory for property data")

    cdef cf.UInt32 actual_size = data_size
    cdef at.AudioStreamBasicDescription* asbd
    try:
        status = at.AudioFileStreamGetProperty(
            stream,
            <at.AudioFileStreamPropertyID>property_id,
            &actual_size,
            buffer
        )

        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "AudioFileStreamGetProperty"))

        # Handle different property types
        if property_id == at.kAudioFileStreamProperty_DataFormat:
            # Return AudioStreamBasicDescription as dict using helper
            return asbd_to_dict(<at.AudioStreamBasicDescription*>buffer)
        elif property_id in [at.kAudioFileStreamProperty_ReadyToProducePackets,
                           at.kAudioFileStreamProperty_FileFormat,
                           at.kAudioFileStreamProperty_MaximumPacketSize,
                           at.kAudioFileStreamProperty_AudioDataPacketCount,
                           at.kAudioFileStreamProperty_BitRate]:
            # Return scalar values
            if data_size == 4:
                return (<cf.UInt32*>buffer)[0]
            elif data_size == 8:
                return (<cf.UInt64*>buffer)[0]
        elif property_id in [at.kAudioFileStreamProperty_AudioDataByteCount,
                           at.kAudioFileStreamProperty_DataOffset]:
            # Return 64-bit values
            return (<cf.UInt64*>buffer)[0]
        else:
            # Return raw bytes for other properties
            return buffer[:actual_size]

    finally:
        free(buffer)


def audio_file_stream_seek(long stream_id, long packet_offset):
    """Seek to a packet offset in the AudioFileStream"""
    cdef at.AudioFileStreamID stream = <at.AudioFileStreamID>stream_id
    cdef cf.SInt64 byte_offset = 0
    cdef at.AudioFileStreamSeekFlags flags
    flags = <at.AudioFileStreamSeekFlags>0

    cdef cf.OSStatus status = at.AudioFileStreamSeek(
        stream,
        <cf.SInt64>packet_offset,
        &byte_offset,
        &flags
    )

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioFileStreamSeek"))

    return {
        'byte_offset': byte_offset,
        'flags': flags,
        'is_estimated': bool(flags & at.kAudioFileStreamSeekFlag_OffsetIsEstimated)
    }


# ============================================================================
# AudioConverter Functions
# ============================================================================

def audio_converter_new(source_format: dict, dest_format: dict) -> int:
    """Create a new AudioConverter

    Args:
        source_format: Source audio format dictionary (AudioStreamBasicDescription)
        dest_format: Destination audio format dictionary (AudioStreamBasicDescription)

    Returns:
        AudioConverter ID
    """
    cdef at.AudioStreamBasicDescription src_format
    cdef at.AudioStreamBasicDescription dst_format
    cdef at.AudioConverterRef converter

    # Set up formats using helper
    dict_to_asbd(source_format, &src_format)
    dict_to_asbd(dest_format, &dst_format)

    cdef cf.OSStatus status = at.AudioConverterNew(&src_format, &dst_format, &converter)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioConverterNew"))

    return <long>converter


def audio_converter_dispose(long converter_id):
    """Dispose of an AudioConverter"""
    cdef at.AudioConverterRef converter = <at.AudioConverterRef>converter_id
    cdef cf.OSStatus status = at.AudioConverterDispose(converter)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioConverterDispose"))


def audio_converter_convert_buffer(long converter_id, bytes input_data) -> bytes:
    """Convert audio data using AudioConverter

    Args:
        converter_id: AudioConverter ID
        input_data: Input audio data bytes

    Returns:
        Converted audio data bytes
    """
    cdef at.AudioConverterRef converter = <at.AudioConverterRef>converter_id
    cdef cf.UInt32 input_data_size = len(input_data)
    cdef cf.UInt32 output_data_size = input_data_size * 4  # Allocate extra space
    cdef char* input_buffer = <char*><bytes>input_data
    cdef char* output_buffer = <char*>malloc(output_data_size)
    cdef cf.OSStatus status

    if output_buffer == <char*>0:
        raise MemoryError("Failed to allocate output buffer")

    try:
        status = at.AudioConverterConvertBuffer(
            converter,
            input_data_size,
            input_buffer,
            &output_data_size,
            output_buffer
        )

        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "AudioConverterConvertBuffer"))

        result = output_buffer[:output_data_size]
        return result
    finally:
        free(output_buffer)


@cython.boundscheck(False)
@cython.wraparound(False)
def audio_converter_convert_buffer_into(long converter_id,
                                         const unsigned char[::1] input_data not None,
                                         unsigned char[::1] output_buffer not None):
    """Convert audio data directly into a provided output buffer (zero-copy).

    This is a high-performance variant of audio_converter_convert_buffer() that:
    1. Accepts memoryview/buffer input (bytes, bytearray, numpy array)
    2. Writes directly to a caller-provided output buffer
    3. Avoids all memory allocation and copying

    Args:
        converter_id: AudioConverter ID from audio_converter_new()
        input_data: Input audio data as contiguous buffer (bytes, bytearray, or numpy array)
        output_buffer: Pre-allocated output buffer (bytearray or numpy array).
                      Must be large enough for converted output (typically 4x input for upsampling)

    Returns:
        Number of bytes written to output_buffer

    Raises:
        RuntimeError: If conversion fails or output buffer is too small

    Example:
        >>> # Create converter (e.g., 44.1kHz -> 48kHz)
        >>> converter = audio_converter_new(source_format, dest_format)
        >>> # Pre-allocate output buffer (4x input size for safety)
        >>> input_data = bytearray(audio_bytes)
        >>> output_buffer = bytearray(len(input_data) * 4)
        >>> bytes_written = audio_converter_convert_buffer_into(
        ...     converter, input_data, output_buffer)
        >>> # Converted data is in output_buffer[:bytes_written]
    """
    cdef at.AudioConverterRef converter = <at.AudioConverterRef>converter_id
    cdef cf.UInt32 input_data_size = <cf.UInt32>input_data.shape[0]
    cdef cf.UInt32 output_data_size = <cf.UInt32>output_buffer.shape[0]
    cdef cf.OSStatus status

    status = at.AudioConverterConvertBuffer(
        converter,
        input_data_size,
        &input_data[0],
        &output_data_size,
        &output_buffer[0]
    )

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioConverterConvertBuffer"))

    return output_data_size


def audio_converter_get_property(long converter_id, int property_id) -> bytes:
    """Get a property from an AudioConverter

    Args:
        converter_id: AudioConverter ID
        property_id: Property ID

    Returns:
        Property data as bytes
    """
    cdef at.AudioConverterRef converter = <at.AudioConverterRef>converter_id
    cdef cf.UInt32 data_size = 0
    cdef cf.OSStatus status

    # Get property size
    status = at.AudioConverterGetPropertyInfo(converter, property_id, &data_size, NULL)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioConverterGetPropertyInfo"))

    if data_size == 0:
        return b''

    cdef char* buffer = <char*>malloc(data_size)
    if buffer == <char*>0:
        raise MemoryError("Failed to allocate buffer")

    try:
        status = at.AudioConverterGetProperty(converter, property_id, &data_size, buffer)
        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "AudioConverterGetProperty"))

        result = buffer[:data_size]
        return result
    finally:
        free(buffer)


def audio_converter_set_property(long converter_id, int property_id, bytes data):
    """Set a property on an AudioConverter

    Args:
        converter_id: AudioConverter ID
        property_id: Property ID
        data: Property data as bytes
    """
    cdef at.AudioConverterRef converter = <at.AudioConverterRef>converter_id
    cdef cf.UInt32 data_size = len(data)
    cdef char* buffer = <char*><bytes>data

    cdef cf.OSStatus status = at.AudioConverterSetProperty(converter, property_id, data_size, buffer)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioConverterSetProperty"))


def audio_converter_reset(long converter_id):
    """Reset an AudioConverter to its initial state"""
    cdef at.AudioConverterRef converter = <at.AudioConverterRef>converter_id
    cdef cf.OSStatus status = at.AudioConverterReset(converter)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioConverterReset"))


# ============================================================================
# AudioConverter Callback-based Complex Conversion
# ============================================================================

cdef struct AudioConverterCallbackData:
    char* input_buffer         # Pointer to input data
    cf.UInt32 input_buffer_size # Total size of input buffer
    cf.UInt32 packets_read     # Packets consumed so far
    cf.UInt32 total_packets    # Total packets available
    cf.UInt32 packet_size      # Size of each packet in bytes
    at.AudioStreamBasicDescription source_format  # Input format


cdef int _check_converter_input(Py_ssize_t data_len, long packet_count,
                                long packet_size) except -1:
    """Raise ValueError unless packet_count packets of packet_size fit in data_len bytes."""
    if packet_size <= 0:
        raise ValueError(f"bytes_per_packet must be positive, got {packet_size}")
    if packet_count < 0 or packet_count > data_len // packet_size:
        raise ValueError(
            f"input_packet_count {packet_count} x bytes_per_packet {packet_size} "
            f"exceeds input size {data_len} bytes"
        )
    return 0


cdef at.OSStatus audio_converter_input_callback(
    at.AudioConverterRef converter,
    cf.UInt32* num_packets,
    at.AudioBufferList* buffer_list,
    at.AudioStreamPacketDescription** packet_descriptions,
    void* user_data
) noexcept nogil:
    """Callback that provides input data to AudioConverter on demand

    This function is called by AudioConverter when it needs more input data.
    It must:
    1. Read the requested number of packets from input
    2. Fill the AudioBufferList with data
    3. Update num_packets with actual count provided
    4. Return 0 for success, or error code
    """
    cdef AudioConverterCallbackData* data
    cdef cf.UInt32 requested_packets
    cdef cf.UInt32 available_packets
    cdef cf.UInt32 packets_to_provide
    cdef cf.UInt32 bytes_to_copy
    cdef cf.UInt32 offset

    if user_data == NULL:
        return -50  # paramErr

    data = <AudioConverterCallbackData*>user_data
    requested_packets = num_packets[0]

    # Calculate how many packets we can provide
    available_packets = data.total_packets - data.packets_read
    if available_packets == 0:
        num_packets[0] = 0
        return 0  # End of data

    packets_to_provide = requested_packets if requested_packets < available_packets else available_packets
    bytes_to_copy = packets_to_provide * data.packet_size

    # Calculate offset into input buffer
    offset = data.packets_read * data.packet_size

    # Point the converter at our data rather than copying into its buffer,
    # whose capacity the callback is not told.
    if buffer_list.mNumberBuffers > 0:
        buffer_list.mBuffers[0].mData = data.input_buffer + offset
        buffer_list.mBuffers[0].mDataByteSize = bytes_to_copy
        buffer_list.mBuffers[0].mNumberChannels = data.source_format.mChannelsPerFrame

    # Update packets read
    data.packets_read += packets_to_provide
    num_packets[0] = packets_to_provide

    return 0  # noErr


def audio_converter_fill_complex_buffer(
    long converter_id,
    bytes input_data not None,
    int input_packet_count,
    int output_packet_count,
    dict source_format_dict
) -> tuple:
    """Convert audio using callback-based API for complex conversions

    This method supports all types of conversions including:
    - Sample rate changes (e.g., 44.1kHz -> 48kHz)
    - Bit depth changes (e.g., 16-bit -> 24-bit)
    - Channel count changes (stereo <-> mono)
    - Codec conversions (e.g., MP3 -> PCM)

    Args:
        converter_id: AudioConverter ID
        input_data: Input audio data as bytes
        input_packet_count: Number of packets in input data
        output_packet_count: Number of output packets to produce
        source_format_dict: Source AudioStreamBasicDescription as dict

    Returns:
        (output_data, actual_packet_count) tuple

    Raises:
        RuntimeError: If conversion fails
        MemoryError: If buffer allocation fails
    """
    cdef at.AudioConverterRef converter = <at.AudioConverterRef>converter_id
    cdef AudioConverterCallbackData callback_data
    cdef at.AudioBufferList* output_buffer_list
    cdef cf.UInt32 output_data_packet_size = output_packet_count
    cdef cf.OSStatus status
    cdef char* output_buffer
    cdef cf.UInt32 output_buffer_size
    cdef bytes result
    cdef char* input_ptr

    _check_converter_input(len(input_data), input_packet_count, source_format_dict['bytes_per_packet'])

    # Get pointer to input data (Python bytes object)
    input_ptr = <char*><bytes>input_data

    # Initialize callback data
    callback_data.input_buffer = input_ptr
    callback_data.input_buffer_size = len(input_data)
    callback_data.packets_read = 0
    callback_data.total_packets = input_packet_count
    callback_data.packet_size = source_format_dict['bytes_per_packet']

    # Fill source format structure using helper
    dict_to_asbd(source_format_dict, &callback_data.source_format)

    # Allocate output buffer (estimate size generously)
    # For sample rate conversion, output size = input_size * (output_rate / input_rate)
    output_buffer_size = len(input_data) * 4  # 4x for safety
    output_buffer = <char*>malloc(output_buffer_size)
    if output_buffer == NULL:
        raise MemoryError("Failed to allocate output buffer")

    # Allocate and initialize AudioBufferList
    output_buffer_list = <at.AudioBufferList*>malloc(sizeof(at.AudioBufferList) + sizeof(at.AudioBuffer))
    if output_buffer_list == NULL:
        free(output_buffer)
        raise MemoryError("Failed to allocate AudioBufferList")

    try:
        output_buffer_list.mNumberBuffers = 1
        output_buffer_list.mBuffers[0].mNumberChannels = callback_data.source_format.mChannelsPerFrame
        output_buffer_list.mBuffers[0].mDataByteSize = output_buffer_size
        output_buffer_list.mBuffers[0].mData = output_buffer

        # Call AudioConverterFillComplexBuffer
        status = at.AudioConverterFillComplexBuffer(
            converter,
            audio_converter_input_callback,  # Our callback function
            &callback_data,                   # User data
            &output_data_packet_size,         # In/Out: packet count
            output_buffer_list,               # Output buffer
            NULL                              # Packet descriptions (optional)
        )

        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "AudioConverterFillComplexBuffer"))

        # Extract result
        actual_bytes = output_buffer_list.mBuffers[0].mDataByteSize
        result = output_buffer[:actual_bytes]

        return (result, output_data_packet_size)

    finally:
        free(output_buffer)
        free(output_buffer_list)


@cython.boundscheck(False)
@cython.wraparound(False)
def audio_converter_fill_complex_buffer_into(
    long converter_id,
    const unsigned char[::1] input_data not None,
    unsigned char[::1] output_buffer not None,
    int input_packet_count,
    int output_packet_count,
    dict source_format_dict
) -> tuple:
    """Convert audio using callback-based API directly into provided buffers (zero-copy).

    This is a high-performance variant of audio_converter_fill_complex_buffer() that:
    1. Accepts memoryview input (bytes, bytearray, numpy array)
    2. Writes converted data directly to caller-provided output buffer
    3. Avoids all memory allocation (except for internal AudioBufferList struct)

    Supports all types of conversions including:
    - Sample rate changes (e.g., 44.1kHz -> 48kHz)
    - Bit depth changes (e.g., 16-bit -> 24-bit)
    - Channel count changes (stereo <-> mono)
    - Codec conversions (e.g., MP3 -> PCM)

    Args:
        converter_id: AudioConverter ID from audio_converter_new()
        input_data: Input audio data as contiguous buffer
        output_buffer: Pre-allocated output buffer (bytearray or numpy uint8 array).
                      Should be 4x input size for sample rate upsampling headroom
        input_packet_count: Number of packets in input data
        output_packet_count: Number of output packets to produce
        source_format_dict: Source AudioStreamBasicDescription as dict

    Returns:
        (bytes_written, actual_packet_count) tuple

    Raises:
        RuntimeError: If conversion fails

    Example:
        >>> # Sample rate conversion 44.1kHz -> 48kHz
        >>> input_data = bytearray(audio_bytes)
        >>> output_buffer = bytearray(len(input_data) * 4)
        >>> bytes_written, packets = audio_converter_fill_complex_buffer_into(
        ...     converter, input_data, output_buffer,
        ...     input_packets, output_packets, source_format)
        >>> # Converted data is in output_buffer[:bytes_written]
    """
    cdef at.AudioConverterRef converter = <at.AudioConverterRef>converter_id
    cdef AudioConverterCallbackData callback_data
    cdef at.AudioBufferList* output_buffer_list
    cdef cf.UInt32 output_data_packet_size = output_packet_count
    cdef cf.OSStatus status
    cdef cf.UInt32 actual_bytes

    _check_converter_input(input_data.shape[0], input_packet_count, source_format_dict['bytes_per_packet'])

    # Initialize callback data pointing directly to input memoryview
    callback_data.input_buffer = <char*>&input_data[0]
    callback_data.input_buffer_size = <cf.UInt32>input_data.shape[0]
    callback_data.packets_read = 0
    callback_data.total_packets = input_packet_count
    callback_data.packet_size = source_format_dict['bytes_per_packet']

    # Fill source format structure using helper
    dict_to_asbd(source_format_dict, &callback_data.source_format)

    # Allocate AudioBufferList (small fixed-size struct, unavoidable)
    output_buffer_list = <at.AudioBufferList*>malloc(sizeof(at.AudioBufferList) + sizeof(at.AudioBuffer))
    if output_buffer_list == NULL:
        raise MemoryError("Failed to allocate AudioBufferList")

    try:
        # Setup output buffer list to point directly to the provided buffer
        output_buffer_list.mNumberBuffers = 1
        output_buffer_list.mBuffers[0].mNumberChannels = callback_data.source_format.mChannelsPerFrame
        output_buffer_list.mBuffers[0].mDataByteSize = <cf.UInt32>output_buffer.shape[0]
        output_buffer_list.mBuffers[0].mData = &output_buffer[0]

        # Call AudioConverterFillComplexBuffer
        status = at.AudioConverterFillComplexBuffer(
            converter,
            audio_converter_input_callback,  # Our callback function
            &callback_data,                   # User data
            &output_data_packet_size,         # In/Out: packet count
            output_buffer_list,               # Output buffer
            NULL                              # Packet descriptions (optional)
        )

        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "AudioConverterFillComplexBuffer"))

        # Return actual bytes written and packet count
        actual_bytes = output_buffer_list.mBuffers[0].mDataByteSize
        return (actual_bytes, output_data_packet_size)

    finally:
        free(output_buffer_list)


# AudioConverter property getters
def get_audio_converter_property_min_input_buffer_size() -> int:
    """Get the minimum input buffer size for an audio converter"""
    return at.kAudioConverterPropertyMinimumInputBufferSize

def get_audio_converter_property_min_output_buffer_size() -> int:
    """Get the minimum output buffer size for an audio converter"""
    return at.kAudioConverterPropertyMinimumOutputBufferSize

def get_audio_converter_property_max_input_packet_size() -> int:
    """Get the maximum input packet size for an audio converter"""
    return at.kAudioConverterPropertyMaximumInputPacketSize

def get_audio_converter_property_max_output_packet_size() -> int:
    """Get the maximum output packet size for an audio converter"""
    return at.kAudioConverterPropertyMaximumOutputPacketSize

def get_audio_converter_property_sample_rate_converter_quality() -> int:
    """Get the sample rate converter quality for an audio converter"""
    return at.kAudioConverterSampleRateConverterQuality

def get_audio_converter_property_codec_quality() -> int:
    """Get the codec quality for an audio converter"""
    return at.kAudioConverterCodecQuality

def get_audio_converter_quality_max() -> int:
    """Get the maximum quality for an audio converter"""
    return at.kAudioConverterQuality_Max

def get_audio_converter_quality_high() -> int:
    """Get the high quality for an audio converter"""
    return at.kAudioConverterQuality_High

def get_audio_converter_quality_medium() -> int:
    """Get the medium quality for an audio converter"""
    return at.kAudioConverterQuality_Medium

def get_audio_converter_quality_low() -> int:
    """Get the low quality for an audio converter"""
    return at.kAudioConverterQuality_Low

def get_audio_converter_quality_min() -> int:
    """Get the minimum quality for an audio converter"""
    return at.kAudioConverterQuality_Min


# ============================================================================
# ExtendedAudioFile Functions
# ============================================================================

def extended_audio_file_open_url(str file_path) -> int:
    """Open an audio file with ExtendedAudioFile

    Args:
        file_path: Path to audio file

    Returns:
        ExtAudioFile ID
    """
    cdef cf.CFStringRef cf_path = cf.CFStringCreateWithCString(NULL, file_path.encode('utf-8'), cf.kCFStringEncodingUTF8)
    cdef cf.CFURLRef url = cf.CFURLCreateWithFileSystemPath(NULL, cf_path, cf.kCFURLPOSIXPathStyle, False)
    cdef at.ExtAudioFileRef ext_file

    if url == NULL:
        cf.CFRelease(cf_path)
        raise ValueError(f"Failed to create URL from path: {file_path}")

    cdef cf.OSStatus status = at.ExtAudioFileOpenURL(url, &ext_file)

    cf.CFRelease(url)
    cf.CFRelease(cf_path)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "ExtAudioFileOpenURL"))

    return <long>ext_file


def extended_audio_file_create_with_url(str file_path, int file_type, source_format: dict,
                                         int codec_manufacturer=0) -> int:
    """Create a new audio file with ExtendedAudioFile

    Args:
        file_path: Path for new audio file
        file_type: Audio file type (e.g., kAudioFileWAVEType)
        source_format: Audio format dictionary (AudioStreamBasicDescription)
        codec_manufacturer: Codec manufacturer code (default: 0)

    Returns:
        ExtAudioFile ID
    """
    cdef cf.CFStringRef cf_path = str_to_cfstring(file_path)
    cdef cf.CFURLRef url = cf.CFURLCreateWithFileSystemPath(NULL, cf_path, cf.kCFURLPOSIXPathStyle, False)
    cdef at.AudioStreamBasicDescription format
    cdef at.ExtAudioFileRef ext_file

    if url == NULL:
        cf.CFRelease(cf_path)
        raise ValueError(f"Failed to create URL from path: {file_path}")

    # Set up audio format using helper
    dict_to_asbd(source_format, &format)

    cdef cf.OSStatus status = at.ExtAudioFileCreateWithURL(
        url,
        file_type,
        &format,
        NULL,  # channel layout
        at.kAudioFileFlags_EraseFile,
        &ext_file
    )

    cf.CFRelease(url)
    cf.CFRelease(cf_path)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "ExtAudioFileCreateWithURL"))

    return <long>ext_file


def extended_audio_file_dispose(long ext_file_id):
    """Dispose of an ExtendedAudioFile"""
    cdef at.ExtAudioFileRef ext_file = <at.ExtAudioFileRef>ext_file_id
    cdef cf.OSStatus status = at.ExtAudioFileDispose(ext_file)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "ExtAudioFileDispose"))


def extended_audio_file_read(long ext_file_id, int num_frames) -> tuple:
    """Read audio frames from ExtendedAudioFile

    Args:
        ext_file_id: ExtAudioFile ID
        num_frames: Number of frames to read

    Returns:
        Tuple of (audio_data_bytes, frames_read)
    """
    cdef at.ExtAudioFileRef ext_file = <at.ExtAudioFileRef>ext_file_id
    cdef cf.UInt32 frames_to_read = num_frames
    cdef cf.UInt32 buffer_size = num_frames * 4 * 2  # Assume stereo 16-bit for now
    cdef char* buffer = <char*>malloc(buffer_size)
    cdef at.AudioBufferList buffer_list
    cdef cf.OSStatus status

    if buffer == <char*>0:
        raise MemoryError("Failed to allocate read buffer")

    try:
        buffer_list.mNumberBuffers = 1
        buffer_list.mBuffers[0].mNumberChannels = 2
        buffer_list.mBuffers[0].mDataByteSize = buffer_size
        buffer_list.mBuffers[0].mData = buffer

        status = at.ExtAudioFileRead(ext_file, &frames_to_read, &buffer_list)
        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "ExtAudioFileRead"))

        actual_size = buffer_list.mBuffers[0].mDataByteSize
        result = buffer[:actual_size]
        return (result, frames_to_read)
    finally:
        free(buffer)


@cython.boundscheck(False)
@cython.wraparound(False)
def extended_audio_file_read_into(long ext_file_id, int num_frames,
                                   unsigned char[::1] buffer not None,
                                   int num_channels=2) -> tuple:
    """Read audio frames from ExtendedAudioFile directly into a provided buffer (zero-copy).

    This is a high-performance variant of extended_audio_file_read() that reads
    directly into a caller-provided buffer, avoiding memory allocation and copying.

    Args:
        ext_file_id: ExtAudioFile ID from extended_audio_file_open_url()
        num_frames: Number of frames to read
        buffer: Pre-allocated buffer (bytearray or numpy uint8 array) to read into.
                Must be large enough: num_frames * num_channels * bytes_per_sample
        num_channels: Number of audio channels (default 2 for stereo)

    Returns:
        Tuple of (bytes_read, frames_read) indicating actual data read.
        The data is written directly into the provided buffer.

    Raises:
        RuntimeError: If the read operation fails
        ValueError: If buffer is too small

    Example:
        >>> ext_file = extended_audio_file_open_url("audio.wav")
        >>> # Pre-allocate buffer for 1024 stereo float32 frames
        >>> buffer = bytearray(1024 * 2 * 4)  # frames * channels * sizeof(float32)
        >>> bytes_read, frames_read = extended_audio_file_read_into(
        ...     ext_file, 1024, buffer, num_channels=2)
        >>> # Data is now in buffer[:bytes_read]
        >>> extended_audio_file_dispose(ext_file)
    """
    cdef at.ExtAudioFileRef ext_file = <at.ExtAudioFileRef>ext_file_id
    cdef cf.UInt32 frames_to_read = num_frames
    cdef cf.UInt32 buffer_size = <cf.UInt32>buffer.shape[0]
    cdef at.AudioBufferList buffer_list
    cdef cf.OSStatus status

    # Validate buffer size (assume float32 samples = 4 bytes per sample)
    cdef cf.UInt32 required_size = num_frames * num_channels * 4
    if buffer_size < required_size:
        raise ValueError(
            f"Buffer too small: {buffer_size} bytes provided, "
            f"but {required_size} bytes required for {num_frames} frames "
            f"({num_channels} channels, 4 bytes/sample)"
        )

    # Setup buffer list to point directly to the provided buffer
    buffer_list.mNumberBuffers = 1
    buffer_list.mBuffers[0].mNumberChannels = num_channels
    buffer_list.mBuffers[0].mDataByteSize = buffer_size
    buffer_list.mBuffers[0].mData = &buffer[0]

    status = at.ExtAudioFileRead(ext_file, &frames_to_read, &buffer_list)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "ExtAudioFileRead"))

    cdef cf.UInt32 actual_size = buffer_list.mBuffers[0].mDataByteSize
    return (actual_size, frames_to_read)


def extended_audio_file_write(long ext_file_id, int num_frames, bytes audio_data,
                              int num_channels=2):
    """Write audio frames to ExtendedAudioFile

    Args:
        ext_file_id: ExtAudioFile ID
        num_frames: Number of frames to write
        audio_data: Audio data bytes (interleaved samples)
        num_channels: Channels in the supplied buffer (default: 2). Must match the
            client data format (the PCM feed) when encoding, or the file format
            otherwise; a wrong value mislabels the buffer and corrupts output.
    """
    cdef at.ExtAudioFileRef ext_file = <at.ExtAudioFileRef>ext_file_id
    cdef cf.UInt32 frames = num_frames
    cdef char* buffer = <char*><bytes>audio_data
    cdef cf.UInt32 buffer_size = len(audio_data)

    cdef at.AudioBufferList buffer_list
    buffer_list.mNumberBuffers = 1
    buffer_list.mBuffers[0].mNumberChannels = num_channels
    buffer_list.mBuffers[0].mDataByteSize = buffer_size
    buffer_list.mBuffers[0].mData = buffer

    cdef cf.OSStatus status = at.ExtAudioFileWrite(ext_file, frames, &buffer_list)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "ExtAudioFileWrite"))


def extended_audio_file_get_property(long ext_file_id, int property_id) -> bytes:
    """Get a property from an ExtendedAudioFile

    Args:
        ext_file_id: ExtAudioFile ID
        property_id: Property ID

    Returns:
        Property data as bytes
    """
    cdef at.ExtAudioFileRef ext_file = <at.ExtAudioFileRef>ext_file_id
    cdef cf.UInt32 data_size = sizeof(at.AudioStreamBasicDescription)  # Start with a reasonable size
    cdef char* buffer = <char*>malloc(data_size)
    cdef cf.OSStatus status

    if buffer == <char*>0:
        raise MemoryError("Failed to allocate buffer")

    try:
        status = at.ExtAudioFileGetProperty(ext_file, property_id, &data_size, buffer)
        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "ExtAudioFileGetProperty"))

        result = buffer[:data_size]
        return result
    finally:
        free(buffer)


def extended_audio_file_set_property(long ext_file_id, int property_id, bytes data):
    """Set a property on an ExtendedAudioFile

    Args:
        ext_file_id: ExtAudioFile ID
        property_id: Property ID
        data: Property data as bytes
    """
    cdef at.ExtAudioFileRef ext_file = <at.ExtAudioFileRef>ext_file_id
    cdef cf.UInt32 data_size = len(data)
    cdef char* buffer = <char*><bytes>data

    cdef cf.OSStatus status = at.ExtAudioFileSetProperty(ext_file, property_id, data_size, buffer)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "ExtAudioFileSetProperty"))


# ExtendedAudioFile property getters
def get_extended_audio_file_property_file_data_format() -> int:
    """Get the file data format for an extended audio file"""
    return at.kExtAudioFileProperty_FileDataFormat

def get_extended_audio_file_property_client_data_format() -> int:
    """Get the client data format for an extended audio file"""
    return at.kExtAudioFileProperty_ClientDataFormat

def get_extended_audio_file_property_file_channel_layout() -> int:
    """Get the file channel layout for an extended audio file"""
    return at.kExtAudioFileProperty_FileChannelLayout

def get_extended_audio_file_property_client_channel_layout() -> int:
    """Get the client channel layout for an extended audio file"""
    return at.kExtAudioFileProperty_ClientChannelLayout

def get_extended_audio_file_property_codec_manufacturer() -> int:
    """Get the codec manufacturer for an extended audio file"""
    return at.kExtAudioFileProperty_CodecManufacturer

def get_extended_audio_file_property_audio_converter() -> int:
    """Get the underlying AudioConverter for an extended audio file.

    Reading this property returns the AudioConverterRef (as a pointer) that the
    ExtAudioFile uses internally for encoding, so codec settings such as the
    encode bitrate can be applied to it.
    """
    return at.kExtAudioFileProperty_AudioConverter

def get_extended_audio_file_property_converter_config() -> int:
    """Get the converter-config property for an extended audio file.

    Setting this property (to NULL) makes the ExtAudioFile re-read its
    converter's current settings, which is how a bitrate change applied to the
    converter takes effect before writing.
    """
    return at.kExtAudioFileProperty_ConverterConfig

def get_extended_audio_file_property_audio_file() -> int:
    """Get the audio file for an extended audio file"""
    return at.kExtAudioFileProperty_AudioFile

def get_extended_audio_file_property_file_length_frames() -> int:
    """Get the file length frames for an extended audio file"""
    return at.kExtAudioFileProperty_FileLengthFrames


# Audio Queue Functions
cdef void audio_queue_output_callback(void* user_data, at.AudioQueueRef queue, at.AudioQueueBufferRef buffer) noexcept:
    """C callback function for audio queue output"""
    # This will be called by CoreAudio when it needs more audio data
    # For now, we'll just enqueue the buffer again to keep playing
    cdef cf.OSStatus status = at.AudioQueueEnqueueBuffer(queue, buffer, 0, NULL)


def audio_queue_new_output(audio_format):
    """Create a new audio output queue"""
    cdef at.AudioStreamBasicDescription format
    cdef at.AudioQueueRef queue

    # Set up the audio format using helper
    dict_to_asbd(audio_format, &format)

    cdef cf.OSStatus status = at.AudioQueueNewOutput(
        &format,
        audio_queue_output_callback,
        NULL,  # user data
        NULL,  # run loop
        NULL,  # run loop mode
        0,     # flags
        &queue
    )

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioQueueNewOutput"))

    return <long>queue


def audio_queue_allocate_buffer(long queue_id, int buffer_size):
    """Allocate a buffer for an audio queue"""
    cdef at.AudioQueueRef queue = <at.AudioQueueRef>queue_id
    cdef at.AudioQueueBufferRef buffer

    cdef cf.OSStatus status = at.AudioQueueAllocateBuffer(
        queue,
        <cf.UInt32>buffer_size,
        &buffer
    )

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioQueueAllocateBuffer"))

    return <long>buffer


def audio_queue_enqueue_buffer(long queue_id, long buffer_id):
    """Enqueue a buffer to an audio queue"""
    cdef at.AudioQueueRef queue = <at.AudioQueueRef>queue_id
    cdef at.AudioQueueBufferRef buffer = <at.AudioQueueBufferRef>buffer_id

    cdef cf.OSStatus status = at.AudioQueueEnqueueBuffer(queue, buffer, 0, NULL)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioQueueEnqueueBuffer"))

    return status


def audio_queue_start(long queue_id):
    """Start an audio queue"""
    cdef at.AudioQueueRef queue = <at.AudioQueueRef>queue_id

    cdef cf.OSStatus status = at.AudioQueueStart(queue, NULL)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioQueueStart"))

    return status


def audio_queue_stop(long queue_id, bint immediate=True):
    """Stop an audio queue"""
    cdef at.AudioQueueRef queue = <at.AudioQueueRef>queue_id

    cdef cf.OSStatus status = at.AudioQueueStop(queue, immediate)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioQueueStop"))

    return status


def audio_queue_dispose(long queue_id, bint immediate=True):
    """Dispose of an audio queue"""
    cdef at.AudioQueueRef queue = <at.AudioQueueRef>queue_id

    cdef cf.OSStatus status = at.AudioQueueDispose(queue, immediate)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioQueueDispose"))

    return status


# ============================================================================
# Constant Getter Functions (Legacy - prefer coremusic.constants enums)
# ============================================================================
#
# These getter functions are retained for backward compatibility.
# For new code, prefer the enum classes in coremusic.constants:
#
#   # Instead of:
#   capi.get_audio_file_property_data_format()
#
#   # Use:
#   from coremusic.constants import AudioFileProperty
#   AudioFileProperty.DATA_FORMAT  # or int(AudioFileProperty.DATA_FORMAT)
#
# The constants module provides:
#   - AudioFileProperty, AudioFileType, AudioFilePermission
#   - AudioFormatID, LinearPCMFormatFlag
#   - AudioConverterProperty, AudioConverterQuality
#   - ExtendedAudioFileProperty
#   - AudioUnitProperty, AudioUnitScope, AudioUnitElement
#   - AudioUnitRenderActionFlags, AudioUnitParameterUnit
#   - AudioQueueProperty, AudioQueueParameter
#   - AudioObjectProperty, AudioDeviceProperty
#   - MIDIStatus, MIDIControlChange
#
# ============================================================================

def get_audio_format_linear_pcm():
    """Get the linear PCM format for an audio format.

    .. deprecated::
        Use ``coremusic.constants.AudioFormatID.LINEAR_PCM`` instead.
    """
    return ca.kAudioFormatLinearPCM

def get_linear_pcm_format_flag_is_signed_integer():
    """Get the signed integer flag for a linear PCM format"""
    return ca.kLinearPCMFormatFlagIsSignedInteger

def get_linear_pcm_format_flag_is_packed():
    """Get the packed flag for a linear PCM format"""
    return ca.kLinearPCMFormatFlagIsPacked

def get_audio_file_wave_type():
    """Get the wave type for an audio file"""
    return at.kAudioFileWAVEType

def get_audio_file_read_permission():
    """Get the read permission for an audio file"""
    return at.kAudioFileReadPermission

def get_audio_file_property_data_format():
    """Get the data format for an audio file"""
    return at.kAudioFilePropertyDataFormat

def get_audio_file_property_maximum_packet_size():
    """Get the maximum packet size for an audio file"""
    return at.kAudioFilePropertyMaximumPacketSize

def get_audio_file_property_audio_data_packet_count():
    """Get the audio data packet count for an audio file"""
    return at.kAudioFilePropertyAudioDataPacketCount

def get_audio_file_property_estimated_duration():
    """Get the estimated duration for an audio file"""
    return at.kAudioFilePropertyEstimatedDuration

# AudioObject/Device property constants
def get_audio_object_property_name():
    """Get the name for an audio object"""
    return ca.kAudioObjectPropertyName

def get_audio_object_property_manufacturer():
    """Get the manufacturer for an audio object"""
    return ca.kAudioObjectPropertyManufacturer

def get_audio_device_property_device_uid():
    """Get the device UID for an audio device"""
    return ca.kAudioDevicePropertyDeviceUID

def get_audio_device_property_model_uid():
    """Get the model UID for an audio device"""
    return ca.kAudioDevicePropertyModelUID

def get_audio_device_property_transport_type():
    """Get the transport type for an audio device"""
    return ca.kAudioDevicePropertyTransportType

def get_audio_device_property_device_is_alive():
    """Get the device is alive for an audio device"""
    return ca.kAudioDevicePropertyDeviceIsAlive

def get_audio_device_property_nominal_sample_rate():
    """Get the nominal sample rate for an audio device"""
    return ca.kAudioDevicePropertyNominalSampleRate

def get_audio_device_property_available_nominal_sample_rates():
    """Get the available nominal sample rates for an audio device"""
    return ca.kAudioDevicePropertyAvailableNominalSampleRates

def get_audio_device_property_is_hidden():
    """Get the is hidden for an audio device"""
    return ca.kAudioDevicePropertyIsHidden

def get_audio_device_property_preferred_channels_for_stereo():
    """Get the preferred channels for stereo for an audio device"""
    return ca.kAudioDevicePropertyPreferredChannelsForStereo

def get_audio_device_property_stream_configuration():
    """Get the stream configuration for an audio device"""
    return ca.kAudioDevicePropertyStreamConfiguration

def get_audio_device_property_volume_scalar():
    """Get the volume scalar property selector (0.0-1.0)"""
    return ca.kAudioDevicePropertyVolumeScalar

def get_audio_device_property_mute():
    """Get the mute property selector"""
    return ca.kAudioDevicePropertyMute

def get_audio_hardware_property_default_output_device():
    """Get the default output device property selector"""
    return ca.kAudioHardwarePropertyDefaultOutputDevice

def get_audio_hardware_property_default_input_device():
    """Get the default input device property selector"""
    return ca.kAudioHardwarePropertyDefaultInputDevice

# AudioObject scope constants
def get_audio_object_property_scope_global():
    """Get the global scope for an audio object"""
    return ca.kAudioObjectPropertyScopeGlobal

def get_audio_object_property_scope_input():
    """Get the input scope for an audio object"""
    return ca.kAudioObjectPropertyScopeInput

def get_audio_object_property_scope_output():
    """Get the output scope for an audio object"""
    return ca.kAudioObjectPropertyScopeOutput

def get_audio_object_property_element_main():
    """Get the main element for an audio object"""
    return ca.kAudioObjectPropertyElementMain


# AudioComponent Functions
def audio_component_find_next(description_dict, long previous_component_id=0):
    """Find an audio component matching the description

    Args:
        description_dict: Dictionary with keys 'type', 'subtype', 'manufacturer', 'flags', 'flags_mask'
        previous_component_id: Optional component ID to continue searching from (for iteration)

    Returns:
        Component ID (long) or None if no more components found
    """
    cdef at.AudioComponentDescription desc
    cdef at.AudioComponent component
    cdef at.AudioComponent previous = NULL

    if previous_component_id != 0:
        previous = <at.AudioComponent>previous_component_id

    desc.componentType = description_dict.get('type', 0)
    desc.componentSubType = description_dict.get('subtype', 0)
    desc.componentManufacturer = description_dict.get('manufacturer', 0)
    desc.componentFlags = description_dict.get('flags', 0)
    desc.componentFlagsMask = description_dict.get('flags_mask', 0)

    component = at.AudioComponentFindNext(previous, &desc)

    if component == NULL:
        return None
    return <long>component


def audio_component_instance_new(long component_id):
    """Create a new instance of an audio component"""
    cdef at.AudioComponent component = <at.AudioComponent>component_id
    cdef at.AudioComponentInstance instance

    cdef cf.OSStatus status = at.AudioComponentInstanceNew(component, &instance)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioComponentInstanceNew"))

    return <long>instance


def audio_component_instance_dispose(long instance_id):
    """Dispose of an audio component instance"""
    cdef at.AudioComponentInstance instance = <at.AudioComponentInstance>instance_id

    cdef cf.OSStatus status = at.AudioComponentInstanceDispose(instance)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioComponentInstanceDispose"))

    return status


def audio_component_copy_name(long component_id):
    """Get the name of an audio component

    Args:
        component_id: AudioComponent ID

    Returns:
        str: The name of the audio component, or None if failed
    """
    cdef at.AudioComponent component = <at.AudioComponent>component_id
    cdef cf.CFStringRef name_ref = NULL

    cdef cf.OSStatus status = at.AudioComponentCopyName(component, &name_ref)
    if status != 0 or name_ref == NULL:
        return None

    # Convert CFString to Python string using helper
    cdef str name = cfstring_to_str(name_ref)
    cf.CFRelease(name_ref)
    return name if name else None


def audio_component_get_description(long component_id):
    """Get the description of an audio component

    Args:
        component_id: AudioComponent ID

    Returns:
        dict: AudioComponentDescription as a dictionary with keys:
              'type', 'subtype', 'manufacturer', 'flags', 'flags_mask'
    """
    cdef at.AudioComponent component = <at.AudioComponent>component_id
    cdef at.AudioComponentDescription desc

    cdef cf.OSStatus status = at.AudioComponentGetDescription(component, &desc)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioComponentGetDescription"))

    return {
        'type': desc.componentType,
        'subtype': desc.componentSubType,
        'manufacturer': desc.componentManufacturer,
        'flags': desc.componentFlags,
        'flags_mask': desc.componentFlagsMask
    }


# AudioUnit Functions
def audio_unit_initialize(long audio_unit_id):
    """Initialize an audio unit"""
    cdef at.AudioUnit unit = <at.AudioUnit>audio_unit_id

    cdef cf.OSStatus status = at.AudioUnitInitialize(unit)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioUnitInitialize"))

    return status


def audio_unit_uninitialize(long audio_unit_id):
    """Uninitialize an audio unit"""
    cdef at.AudioUnit unit = <at.AudioUnit>audio_unit_id

    cdef cf.OSStatus status = at.AudioUnitUninitialize(unit)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioUnitUninitialize"))

    return status


def audio_unit_set_property(long audio_unit_id, int property_id, int scope, int element, bytes data):
    """Set a property on an audio unit"""
    cdef at.AudioUnit unit = <at.AudioUnit>audio_unit_id
    cdef cf.OSStatus status

    if isinstance(data, bytes):
        # Handle raw bytes data
        status = at.AudioUnitSetProperty(unit,
                                         <at.AudioUnitPropertyID>property_id,
                                         <at.AudioUnitScope>scope,
                                         <at.AudioUnitElement>element,
                                         <const char*>data,
                                         <cf.UInt32>len(data))
    else:
        raise ValueError("data must be bytes")

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioUnitSetProperty"))

    return status


def audio_unit_get_property(long audio_unit_id, int property_id, int scope, int element):
    """Get a property from an audio unit"""
    cdef at.AudioUnit unit = <at.AudioUnit>audio_unit_id
    cdef cf.UInt32 data_size = 0
    cdef cf.Boolean writable = 0
    cdef cf.OSStatus status

    # Get the size of the property
    status = at.AudioUnitGetPropertyInfo(unit,
                                         <at.AudioUnitPropertyID>property_id,
                                         <at.AudioUnitScope>scope,
                                         <at.AudioUnitElement>element,
                                         &data_size,
                                         &writable)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioUnitGetPropertyInfo"))

    # Allocate buffer and get the property
    cdef char* buffer = <char*>malloc(data_size)
    if not buffer:
        raise MemoryError("Could not allocate buffer for property data")

    try:
        status = at.AudioUnitGetProperty(unit,
                                         <at.AudioUnitPropertyID>property_id,
                                         <at.AudioUnitScope>scope,
                                         <at.AudioUnitElement>element,
                                         buffer,
                                         &data_size)

        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "AudioUnitGetProperty"))

        return buffer[:data_size]

    finally:
        free(buffer)


def audio_output_unit_start(long audio_unit_id):
    """Start an output audio unit"""
    cdef at.AudioUnit unit = <at.AudioUnit>audio_unit_id

    cdef cf.OSStatus status = at.AudioOutputUnitStart(unit)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioOutputUnitStart"))

    return status


def audio_output_unit_stop(long audio_unit_id):
    """Stop an output audio unit"""
    cdef at.AudioUnit unit = <at.AudioUnit>audio_unit_id

    cdef cf.OSStatus status = at.AudioOutputUnitStop(unit)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioOutputUnitStop"))

    return status


# AudioUnit Plugin Discovery and Management Functions

def audio_unit_find_all_components(component_type=None, component_subtype=None, manufacturer=None):
    """Find all AudioUnit components matching the criteria

    Args:
        component_type: AudioUnit type (e.g., 'aufx' for effects, 'aumu' for instruments)
        component_subtype: AudioUnit subtype (specific effect/instrument type)
        manufacturer: Manufacturer code (e.g., 'appl' for Apple)

    Returns:
        List of component IDs
    """
    cdef at.AudioComponentDescription desc
    cdef at.AudioComponent component = NULL
    cdef list components = []

    # Set up description for search
    desc.componentType = fourchar_to_int(component_type) if component_type else 0
    desc.componentSubType = fourchar_to_int(component_subtype) if component_subtype else 0
    desc.componentManufacturer = fourchar_to_int(manufacturer) if manufacturer else 0
    desc.componentFlags = 0
    desc.componentFlagsMask = 0

    # Find all matching components
    while True:
        component = at.AudioComponentFindNext(component, &desc)
        if component == NULL:
            break
        components.append(<long>component)

    return components


def audio_unit_get_component_info(long component_id):
    """Get detailed information about an AudioUnit component

    Args:
        component_id: Component ID from audio_unit_find_all_components

    Returns:
        Dictionary with keys: name, type, subtype, manufacturer, version
    """
    cdef at.AudioComponent component = <at.AudioComponent>component_id
    cdef at.AudioComponentDescription desc
    cdef cf.CFStringRef name_ref = NULL
    cdef cf.UInt32 version = 0
    cdef cf.OSStatus status
    cdef char buffer[STRING_BUFFER_SIZE]

    # Get component description
    status = at.AudioComponentGetDescription(component, &desc)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioComponentGetDescription"))

    # Get component name
    status = at.AudioComponentCopyName(component, &name_ref)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioComponentCopyName"))

    # Convert CFString to Python string
    name = ""
    if name_ref != NULL:
        if cf.CFStringGetCString(name_ref, buffer, sizeof(buffer), cf.kCFStringEncodingUTF8):
            name = buffer.decode('utf-8')
        cf.CFRelease(name_ref)

    # Get component version
    status = at.AudioComponentGetVersion(component, &version)
    if status != 0:
        version = 0  # Non-critical, just set to 0

    return {
        'name': name,
        'type': int_to_fourchar(desc.componentType),
        'subtype': int_to_fourchar(desc.componentSubType),
        'manufacturer': int_to_fourchar(desc.componentManufacturer),
        'version': version,
        'component_id': component_id
    }


def audio_unit_get_parameter_list(long audio_unit_id, scope=0, element=0):
    """Get list of parameter IDs for an AudioUnit

    Args:
        audio_unit_id: AudioUnit instance ID
        scope: Parameter scope (0=global, 1=input, 2=output)
        element: Element number (usually 0)

    Returns:
        List of parameter IDs
    """
    cdef at.AudioUnit unit = <at.AudioUnit>audio_unit_id
    cdef cf.UInt32 data_size = 0
    cdef cf.Boolean writable = 0
    cdef cf.OSStatus status
    cdef at.AudioUnitParameterID* param_list = NULL
    cdef cf.UInt32 num_params
    cdef list result = []

    # Get size of parameter list
    status = at.AudioUnitGetPropertyInfo(
        unit,
        at.kAudioUnitProperty_ParameterList,
        <at.AudioUnitScope>scope,
        <at.AudioUnitElement>element,
        &data_size,
        &writable
    )

    if status != 0 or data_size == 0:
        return []  # No parameters

    # Allocate buffer for parameter list
    num_params = data_size // sizeof(at.AudioUnitParameterID)
    param_list = <at.AudioUnitParameterID*>malloc(data_size)
    if param_list == NULL:
        raise MemoryError("Could not allocate parameter list buffer")

    try:
        # Get parameter list
        status = at.AudioUnitGetProperty(
            unit,
            at.kAudioUnitProperty_ParameterList,
            <at.AudioUnitScope>scope,
            <at.AudioUnitElement>element,
            param_list,
            &data_size
        )

        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "AudioUnitGetProperty"))

        # Convert to Python list
        for i in range(num_params):
            result.append(param_list[i])

        return result

    finally:
        free(param_list)


def audio_unit_get_parameter_info(long audio_unit_id, param_id, scope=0):
    """Get detailed information about a parameter

    Args:
        audio_unit_id: AudioUnit instance ID
        param_id: Parameter ID
        scope: Parameter scope (0=global, 1=input, 2=output)

    Returns:
        Dictionary with parameter metadata
    """
    cdef at.AudioUnit unit = <at.AudioUnit>audio_unit_id
    cdef at.AudioUnitParameterInfo param_info
    cdef cf.UInt32 data_size = sizeof(at.AudioUnitParameterInfo)
    cdef cf.OSStatus status
    cdef char buffer[STRING_BUFFER_SIZE]

    # Get parameter info
    # NOTE: For kAudioUnitProperty_ParameterInfo, the element argument should be the parameter ID
    status = at.AudioUnitGetProperty(
        unit,
        at.kAudioUnitProperty_ParameterInfo,
        <at.AudioUnitScope>scope,
        <at.AudioUnitElement>param_id,  # Use param_id as element
        &param_info,
        &data_size
    )

    if status != 0:
        raise RuntimeError(f"AudioUnitGetProperty (ParameterInfo) failed with status: {status}")

    # Extract name (prefer CFString if available)
    name = ""
    if param_info.cfNameString != NULL:
        # Verify it's actually a CFString before trying to use it
        if cf.CFGetTypeID(<cf.CFTypeRef>param_info.cfNameString) == cf.CFStringGetTypeID():
            if cf.CFStringGetCString(param_info.cfNameString, buffer, sizeof(buffer), cf.kCFStringEncodingUTF8):
                name = buffer.decode('utf-8')

    # If we still don't have a name, use the C string name
    if not name:
        name = param_info.name[:52].decode('utf-8', errors='ignore').rstrip('\x00')

    # Extract unit name
    unit_name = ""
    if param_info.unitName != NULL:
        # Verify it's actually a CFString
        if cf.CFGetTypeID(<cf.CFTypeRef>param_info.unitName) == cf.CFStringGetTypeID():
            if cf.CFStringGetCString(param_info.unitName, buffer, sizeof(buffer), cf.kCFStringEncodingUTF8):
                unit_name = buffer.decode('utf-8')

    return {
        'param_id': param_id,
        'name': name,
        'unit_name': unit_name,
        'unit': param_info.unit,
        'min_value': param_info.minValue,
        'max_value': param_info.maxValue,
        'default_value': param_info.defaultValue,
        'flags': param_info.flags,
        'clump_id': param_info.clumpID
    }


def audio_unit_get_parameter(long audio_unit_id, param_id, scope=0, element=0):
    """Get current value of a parameter

    Args:
        audio_unit_id: AudioUnit instance ID
        param_id: Parameter ID
        scope: Parameter scope (0=global, 1=input, 2=output)
        element: Element number (usually 0)

    Returns:
        Current parameter value (float)
    """
    cdef at.AudioUnit unit = <at.AudioUnit>audio_unit_id
    cdef at.AudioUnitParameterValue value = 0.0
    cdef cf.OSStatus status

    status = at.AudioUnitGetParameter(
        unit,
        <at.AudioUnitParameterID>param_id,
        <at.AudioUnitScope>scope,
        <at.AudioUnitElement>element,
        &value
    )

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioUnitGetParameter"))

    return value


def audio_unit_set_parameter(long audio_unit_id, param_id, value, scope=0, element=0):
    """Set value of a parameter

    Args:
        audio_unit_id: AudioUnit instance ID
        param_id: Parameter ID
        value: New parameter value (float)
        scope: Parameter scope (0=global, 1=input, 2=output)
        element: Element number (usually 0)
    """
    cdef at.AudioUnit unit = <at.AudioUnit>audio_unit_id
    cdef cf.OSStatus status

    status = at.AudioUnitSetParameter(
        unit,
        <at.AudioUnitParameterID>param_id,
        <at.AudioUnitScope>scope,
        <at.AudioUnitElement>element,
        <at.AudioUnitParameterValue>value,
        0  # buffer offset in frames
    )

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioUnitSetParameter"))

    return 0


def audio_unit_get_factory_presets(long audio_unit_id):
    """Get list of factory presets for an AudioUnit

    Args:
        audio_unit_id: AudioUnit instance ID

    Returns:
        List of dictionaries with keys: number, name
    """
    # Declare C variables
    cdef at.AudioUnit unit = <at.AudioUnit>audio_unit_id
    cdef cf.UInt32 data_size = 0
    cdef cf.Boolean writable = 0
    cdef cf.OSStatus status
    cdef cf.CFArrayRef presets_array = NULL
    cdef cf.CFIndex num_presets
    cdef at.AUPreset* preset
    cdef char buffer[STRING_BUFFER_SIZE]
    cdef cf.SInt32 preset_number
    cdef str preset_name
    cdef list result = []

    # Get factory presets property
    status = at.AudioUnitGetPropertyInfo(
        unit,
        at.kAudioUnitProperty_FactoryPresets,
        at.kAudioUnitScope_Global,
        0,
        &data_size,
        &writable
    )

    if status != 0 or data_size == 0:
        return []  # No factory presets

    # Get the presets array
    data_size = sizeof(cf.CFArrayRef)
    status = at.AudioUnitGetProperty(
        unit,
        at.kAudioUnitProperty_FactoryPresets,
        at.kAudioUnitScope_Global,
        0,
        &presets_array,
        &data_size
    )

    if status != 0:
        return []

    if presets_array == NULL:
        return []

    # Get preset count
    num_presets = cf.CFArrayGetCount(presets_array)

    # If no presets, clean up and return empty list
    if num_presets == 0:
        cf.CFRelease(<cf.CFTypeRef>presets_array)
        return []

    # Extract presets from CFArray
    # NOTE: According to Apple TechNote TN2157, kAudioUnitProperty_FactoryPresets
    # returns a CFArray of AUPreset structs (not CFDictionaries!)
    try:
        for i in range(num_presets):
            # Get pointer to AUPreset struct from the array
            preset = <at.AUPreset*>cf.CFArrayGetValueAtIndex(presets_array, i)
            if preset != NULL:
                preset_number = preset.presetNumber
                preset_name = ""

                # Get preset name from the CFStringRef in the struct
                if preset.presetName != NULL:
                    if cf.CFStringGetCString(preset.presetName, buffer, sizeof(buffer), 0x08000100):
                        preset_name = buffer.decode('utf-8')

                result.append({
                    'number': preset_number,
                    'name': preset_name
                })
    finally:
        # Release the presets array
        if presets_array != NULL:
            cf.CFRelease(<cf.CFTypeRef>presets_array)

    return result


def audio_unit_set_current_preset(long audio_unit_id, preset_number):
    """Set the current preset for an AudioUnit

    Args:
        audio_unit_id: AudioUnit instance ID
        preset_number: Preset number from factory presets list
    """
    cdef at.AudioUnit unit = <at.AudioUnit>audio_unit_id
    cdef at.AUPreset preset
    cdef cf.OSStatus status

    # Note: We can't easily create CFString here, so we just set the number
    # The AudioUnit will look up the preset by number
    preset.presetNumber = preset_number
    preset.presetName = NULL

    status = at.AudioUnitSetProperty(
        unit,
        at.kAudioUnitProperty_PresentPreset,
        at.kAudioUnitScope_Global,
        0,
        &preset,
        sizeof(at.AUPreset)
    )

    if status != 0:
        raise RuntimeError(f"AudioUnitSetProperty (PresentPreset) failed with status: {status}")

    return 0


def audio_unit_render(long audio_unit_id, input_data, num_frames, sample_rate=44100.0, num_channels=2):
    """Process audio through an AudioUnit

    Args:
        audio_unit_id: AudioUnit instance ID
        input_data: Input audio data as bytes (interleaved float32)
        num_frames: Number of frames to process
        sample_rate: Sample rate (default 44100.0)
        num_channels: Number of channels (default 2)

    Returns:
        Processed audio data as bytes
    """
    cdef at.AudioUnit unit = <at.AudioUnit>audio_unit_id
    cdef cf.OSStatus status
    cdef at.AudioUnitRenderActionFlags flags = 0
    cdef ca.AudioTimeStamp timestamp
    cdef ca.AudioBufferList* buffer_list = NULL
    cdef cf.UInt32 buffer_size = num_frames * num_channels * sizeof(cf.Float32)
    cdef bytes output_data

    # Allocate AudioBufferList
    buffer_list = <ca.AudioBufferList*>malloc(
        sizeof(ca.AudioBufferList) + 0 * sizeof(ca.AudioBuffer)
    )
    if buffer_list == NULL:
        raise MemoryError("Could not allocate AudioBufferList")

    try:
        # Setup buffer list
        buffer_list.mNumberBuffers = 1
        buffer_list.mBuffers[0].mNumberChannels = num_channels
        buffer_list.mBuffers[0].mDataByteSize = buffer_size
        buffer_list.mBuffers[0].mData = malloc(buffer_size)

        if buffer_list.mBuffers[0].mData == NULL:
            raise MemoryError("Could not allocate audio buffer")

        # Copy input data to buffer
        memcpy(buffer_list.mBuffers[0].mData, <const char*>input_data, min(buffer_size, len(input_data)))

        # Setup timestamp
        memset(&timestamp, 0, sizeof(ca.AudioTimeStamp))
        timestamp.mSampleTime = 0
        timestamp.mFlags = ca.kAudioTimeStampSampleTimeValid

        # Render audio
        status = at.AudioUnitRender(
            unit,
            &flags,
            &timestamp,
            0,  # output bus
            <cf.UInt32>num_frames,
            buffer_list
        )

        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "AudioUnitRender"))

        # Copy output data
        output_data = (<char*>buffer_list.mBuffers[0].mData)[:buffer_size]

        return output_data

    finally:
        if buffer_list != NULL:
            if buffer_list.mBuffers[0].mData != NULL:
                free(buffer_list.mBuffers[0].mData)
            free(buffer_list)


def audio_unit_render_instrument(long audio_unit_id, num_frames, double sample_time,
                                 sample_rate=44100.0, num_channels=2):
    """Render an instrument (music device) AudioUnit into interleaved float32.

    Instrument units such as DLSMusicDevice expose a non-interleaved float32
    output (one AudioBuffer per channel). The interleaved single-buffer layout
    used by ``audio_unit_render`` is rejected with paramErr, so this function
    builds a non-interleaved AudioBufferList, renders, and interleaves the
    result for convenient WAV writing.

    Args:
        audio_unit_id: Instrument AudioUnit instance ID.
        num_frames: Number of frames to render.
        sample_time: Timeline position in frames. Must advance across calls
            (0, N, 2N, ...) so the instrument sees a monotonic timeline.
        sample_rate: Sample rate (unused by the render but kept for symmetry).
        num_channels: Output channel count (number of non-interleaved buffers).

    Returns:
        Rendered audio as interleaved float32 bytes (num_frames * num_channels).
    """
    cdef at.AudioUnit unit = <at.AudioUnit>audio_unit_id
    cdef cf.OSStatus status
    cdef at.AudioUnitRenderActionFlags flags = 0
    cdef ca.AudioTimeStamp timestamp
    cdef ca.AudioBufferList* buffer_list = NULL
    cdef cf.UInt32 nch = <cf.UInt32>num_channels
    cdef cf.UInt32 nframes = <cf.UInt32>num_frames
    cdef cf.UInt32 per_channel_bytes = nframes * <cf.UInt32>sizeof(cf.Float32)
    cdef cf.UInt32 i, frame, ch
    cdef cf.Float32* src
    cdef cf.Float32* interleaved = NULL
    cdef bytes output_data

    if nch == 0:
        return b""

    # AudioBufferList with one buffer per channel (non-interleaved).
    # calloc: the cleanup loop frees every mData, including ones never assigned.
    buffer_list = <ca.AudioBufferList*>calloc(
        1, sizeof(ca.AudioBufferList) + (nch - 1) * sizeof(ca.AudioBuffer)
    )
    if buffer_list == NULL:
        raise MemoryError("Could not allocate AudioBufferList")

    try:
        buffer_list.mNumberBuffers = nch
        for i in range(nch):
            buffer_list.mBuffers[i].mNumberChannels = 1
            buffer_list.mBuffers[i].mDataByteSize = per_channel_bytes
            buffer_list.mBuffers[i].mData = malloc(per_channel_bytes)
            if buffer_list.mBuffers[i].mData == NULL:
                raise MemoryError("Could not allocate channel buffer")
            memset(buffer_list.mBuffers[i].mData, 0, per_channel_bytes)

        memset(&timestamp, 0, sizeof(ca.AudioTimeStamp))
        timestamp.mSampleTime = sample_time
        timestamp.mFlags = ca.kAudioTimeStampSampleTimeValid

        status = at.AudioUnitRender(
            unit, &flags, &timestamp, 0, nframes, buffer_list
        )
        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "AudioUnitRender"))

        # Interleave channel buffers into a single float32 buffer.
        interleaved = <cf.Float32*>malloc(nframes * nch * sizeof(cf.Float32))
        if interleaved == NULL:
            raise MemoryError("Could not allocate interleave buffer")
        for ch in range(nch):
            src = <cf.Float32*>buffer_list.mBuffers[ch].mData
            for frame in range(nframes):
                interleaved[frame * nch + ch] = src[frame]

        output_data = (<char*>interleaved)[:nframes * nch * sizeof(cf.Float32)]
        return output_data

    finally:
        if interleaved != NULL:
            free(interleaved)
        if buffer_list != NULL:
            for i in range(buffer_list.mNumberBuffers):
                if buffer_list.mBuffers[i].mData != NULL:
                    free(buffer_list.mBuffers[i].mData)
            free(buffer_list)


ctypedef struct EffectInputControl:
    const cf.Float32* input     # interleaved input, num_frames * channels floats
    cf.UInt32 num_frames        # number of valid input frames available
    cf.UInt32 channels


cdef cf.OSStatus effect_input_callback(
    void* user_data,
    at.AudioUnitRenderActionFlags* action_flags,
    const ca.AudioTimeStamp* time_stamp,
    cf.UInt32 bus_number,
    cf.UInt32 in_frames,
    ca.AudioBufferList* io_data
) noexcept nogil:
    """Serve the caller's interleaved input to an effect that pulls its input.

    Adapts to whichever layout the effect requests (interleaved single buffer,
    or one buffer per channel). Runs synchronously inside AudioUnitRender.
    """
    cdef EffectInputControl* c = <EffectInputControl*>user_data
    cdef cf.UInt32 nb, ch, frame, copyf
    cdef cf.Float32* dst
    if c == NULL or io_data == NULL:
        return 0
    nb = io_data.mNumberBuffers
    copyf = in_frames if in_frames < c.num_frames else c.num_frames

    if nb == 1 and io_data.mBuffers[0].mNumberChannels == c.channels:
        # Interleaved input buffer.
        dst = <cf.Float32*>io_data.mBuffers[0].mData
        if dst != NULL:
            memset(dst, 0, in_frames * c.channels * sizeof(cf.Float32))
            memcpy(dst, c.input, copyf * c.channels * sizeof(cf.Float32))
    else:
        # Non-interleaved: one buffer per channel.
        for ch in range(nb):
            dst = <cf.Float32*>io_data.mBuffers[ch].mData
            if dst == NULL:
                continue
            for frame in range(in_frames):
                if frame < copyf and ch < c.channels:
                    dst[frame] = c.input[frame * c.channels + ch]
                else:
                    dst[frame] = 0.0
    return 0


def audio_unit_render_effect(long audio_unit_id, input_data, num_frames,
                             sample_rate=44100.0, num_channels=2):
    """Render interleaved float32 audio through an effect AudioUnit offline.

    Feeds the input via an input render callback (so the effect pulls it the way
    it expects) and reads the effect's output -- handling the canonical
    non-interleaved float32 layout that ``audio_unit_render`` cannot. Returns
    interleaved float32 bytes (num_frames * num_channels).

    Args:
        audio_unit_id: Initialized effect AudioUnit instance id.
        input_data: Interleaved float32 input bytes.
        num_frames: Frames to render.
        sample_rate: Sample rate (informational; the unit keeps its own format).
        num_channels: Interleaved channel count of the input/returned buffer.
    """
    cdef at.AudioUnit unit = <at.AudioUnit>audio_unit_id
    cdef cf.OSStatus status
    cdef at.AudioUnitRenderActionFlags flags = 0
    cdef ca.AudioTimeStamp timestamp
    cdef at.AudioStreamBasicDescription out_fmt
    cdef cf.UInt32 fmt_size = sizeof(out_fmt)
    cdef cf.UInt32 nframes = <cf.UInt32>num_frames
    cdef cf.UInt32 nch = <cf.UInt32>num_channels
    cdef cf.UInt32 out_ch, i, frame, ch, nbuf, avail_frames
    cdef cf.UInt32 max_fps = 0, max_fps_size = sizeof(max_fps)
    cdef cf.UInt32 block, offset, sub, in_here
    cdef double sample_time = 0.0
    cdef bint out_noninterleaved
    cdef at.AURenderCallbackStruct cb
    cdef ca.AudioBufferList* out_list = NULL
    cdef EffectInputControl ctl
    cdef cf.Float32* interleaved = NULL
    cdef cf.Float32* src
    cdef cf.Float32* input_base
    cdef bytes output_data
    cdef const unsigned char[::1] in_view = input_data

    if nch == 0 or nframes == 0:
        return b""

    # Query the effect's output stream format so we allocate a matching buffer.
    status = at.AudioUnitGetProperty(
        unit, at.kAudioUnitProperty_StreamFormat,
        at.kAudioUnitScope_Output, 0, &out_fmt, &fmt_size)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioUnitGetProperty(StreamFormat)"))
    out_ch = out_fmt.mChannelsPerFrame
    if out_ch == 0:
        out_ch = nch
    out_noninterleaved = (out_fmt.mFormatFlags & ca.kLinearPCMFormatFlagIsNonInterleaved) != 0

    # Render in sub-blocks no larger than the unit's MaximumFramesPerSlice
    # (which cannot be raised once the unit is initialized). Advancing the input
    # slice and the timeline keeps time-based effects (delay, reverb) correct.
    if at.AudioUnitGetProperty(unit, at.kAudioUnitProperty_MaximumFramesPerSlice,
                               at.kAudioUnitScope_Global, 0,
                               &max_fps, &max_fps_size) != 0 or max_fps == 0:
        max_fps = 1156  # CoreAudio default
    block = max_fps if max_fps < nframes else nframes

    avail_frames = <cf.UInt32>(in_view.shape[0] // (nch * sizeof(cf.Float32)))
    input_base = <cf.Float32*>&in_view[0]
    ctl.channels = nch
    cb.inputProc = effect_input_callback
    cb.inputProcRefCon = <void*>&ctl
    status = at.AudioUnitSetProperty(
        unit, at.kAudioUnitProperty_SetRenderCallback,
        at.kAudioUnitScope_Input, 0, &cb, sizeof(cb))
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioUnitSetProperty(SetRenderCallback)"))

    if out_noninterleaved:
        nbuf = out_ch
    else:
        nbuf = 1
    # calloc: the cleanup loop frees every mData, including ones never assigned.
    out_list = <ca.AudioBufferList*>calloc(
        1, sizeof(ca.AudioBufferList) + (nbuf - 1) * sizeof(ca.AudioBuffer))
    if out_list == NULL:
        raise MemoryError("Could not allocate output buffer list")

    try:
        out_list.mNumberBuffers = nbuf
        # Allocate each output buffer for the maximum sub-block size (block).
        if out_noninterleaved:
            for i in range(nbuf):
                out_list.mBuffers[i].mNumberChannels = 1
                out_list.mBuffers[i].mData = malloc(block * sizeof(cf.Float32))
                if out_list.mBuffers[i].mData == NULL:
                    raise MemoryError("Could not allocate output channel buffer")
        else:
            out_list.mBuffers[0].mNumberChannels = out_ch
            out_list.mBuffers[0].mData = malloc(block * out_ch * sizeof(cf.Float32))
            if out_list.mBuffers[0].mData == NULL:
                raise MemoryError("Could not allocate output buffer")

        interleaved = <cf.Float32*>malloc(nframes * nch * sizeof(cf.Float32))
        if interleaved == NULL:
            raise MemoryError("Could not allocate interleave buffer")

        offset = 0
        while offset < nframes:
            sub = block if (offset + block) <= nframes else (nframes - offset)

            # Serve this sub-block's input slice (clamped to available frames).
            ctl.input = input_base + <size_t>offset * nch
            if offset >= avail_frames:
                in_here = 0
            else:
                in_here = avail_frames - offset
            ctl.num_frames = sub if sub < in_here else in_here

            if out_noninterleaved:
                for i in range(nbuf):
                    out_list.mBuffers[i].mDataByteSize = sub * <cf.UInt32>sizeof(cf.Float32)
                    memset(out_list.mBuffers[i].mData, 0, sub * sizeof(cf.Float32))
            else:
                out_list.mBuffers[0].mDataByteSize = sub * out_ch * <cf.UInt32>sizeof(cf.Float32)
                memset(out_list.mBuffers[0].mData, 0, sub * out_ch * sizeof(cf.Float32))

            memset(&timestamp, 0, sizeof(ca.AudioTimeStamp))
            timestamp.mSampleTime = sample_time
            timestamp.mFlags = ca.kAudioTimeStampSampleTimeValid
            flags = 0

            status = at.AudioUnitRender(unit, &flags, &timestamp, 0, sub, out_list)
            if status != 0:
                raise RuntimeError(format_osstatus_error(status, "AudioUnitRender"))

            # Re-interleave this sub-block into the full output buffer.
            if out_noninterleaved:
                for ch in range(nch):
                    if ch < out_ch:
                        src = <cf.Float32*>out_list.mBuffers[ch].mData
                        for frame in range(sub):
                            interleaved[(offset + frame) * nch + ch] = src[frame]
                    else:
                        for frame in range(sub):
                            interleaved[(offset + frame) * nch + ch] = 0.0
            else:
                src = <cf.Float32*>out_list.mBuffers[0].mData
                for frame in range(sub):
                    for ch in range(nch):
                        if ch < out_ch:
                            interleaved[(offset + frame) * nch + ch] = src[frame * out_ch + ch]
                        else:
                            interleaved[(offset + frame) * nch + ch] = 0.0

            sample_time += sub
            offset += sub

        output_data = (<char*>interleaved)[:nframes * nch * sizeof(cf.Float32)]
        return output_data
    finally:
        # Remove the callback so the freed stack struct can never be re-pulled.
        cb.inputProc = NULL
        cb.inputProcRefCon = NULL
        at.AudioUnitSetProperty(unit, at.kAudioUnitProperty_SetRenderCallback,
                                at.kAudioUnitScope_Input, 0, &cb, sizeof(cb))
        if interleaved != NULL:
            free(interleaved)
        if out_list != NULL:
            for i in range(out_list.mNumberBuffers):
                if out_list.mBuffers[i].mData != NULL:
                    free(out_list.mBuffers[i].mData)
            free(out_list)


@cython.boundscheck(False)
@cython.wraparound(False)
def audio_unit_render_into(long audio_unit_id,
                           const unsigned char[::1] input_data not None,
                           unsigned char[::1] output_buffer not None,
                           int num_frames,
                           int num_channels=2):
    """Process audio through an AudioUnit directly into provided buffers (zero-copy).

    This is a high-performance variant of audio_unit_render() that:
    1. Accepts memoryview input (bytes, bytearray, numpy array)
    2. Writes processed audio directly to caller-provided output buffer
    3. Avoids all memory allocation and copying

    Args:
        audio_unit_id: AudioUnit instance ID from audio_component_instance_new()
        input_data: Input audio data as contiguous buffer (interleaved float32)
        output_buffer: Pre-allocated output buffer (bytearray or numpy uint8 array).
                      Must be at least num_frames * num_channels * 4 bytes
        num_frames: Number of frames to process
        num_channels: Number of channels (default 2)

    Returns:
        Number of bytes written to output_buffer

    Raises:
        RuntimeError: If the render operation fails
        ValueError: If buffers are too small

    Example:
        >>> # Process 1024 stereo float32 frames
        >>> input_data = bytearray(audio_bytes)
        >>> output_buffer = bytearray(1024 * 2 * 4)  # frames * channels * sizeof(float32)
        >>> bytes_written = audio_unit_render_into(
        ...     unit_id, input_data, output_buffer, 1024, num_channels=2)
        >>> # Processed data is in output_buffer[:bytes_written]
    """
    cdef at.AudioUnit unit = <at.AudioUnit>audio_unit_id
    cdef cf.OSStatus status
    cdef at.AudioUnitRenderActionFlags flags = 0
    cdef ca.AudioTimeStamp timestamp
    cdef ca.AudioBufferList buffer_list
    cdef cf.UInt32 buffer_size = num_frames * num_channels * sizeof(cf.Float32)

    # Validate buffer sizes
    if <cf.UInt32>input_data.shape[0] < buffer_size:
        raise ValueError(
            f"Input buffer too small: {input_data.shape[0]} bytes provided, "
            f"but {buffer_size} bytes required for {num_frames} frames"
        )
    if <cf.UInt32>output_buffer.shape[0] < buffer_size:
        raise ValueError(
            f"Output buffer too small: {output_buffer.shape[0]} bytes provided, "
            f"but {buffer_size} bytes required for {num_frames} frames"
        )

    # Copy input data to output buffer (AudioUnitRender operates in-place)
    memcpy(&output_buffer[0], &input_data[0], buffer_size)

    # Setup buffer list to point directly to the output buffer
    buffer_list.mNumberBuffers = 1
    buffer_list.mBuffers[0].mNumberChannels = num_channels
    buffer_list.mBuffers[0].mDataByteSize = buffer_size
    buffer_list.mBuffers[0].mData = &output_buffer[0]

    # Setup timestamp
    memset(&timestamp, 0, sizeof(ca.AudioTimeStamp))
    timestamp.mSampleTime = 0
    timestamp.mFlags = ca.kAudioTimeStampSampleTimeValid

    # Render audio
    status = at.AudioUnitRender(
        unit,
        &flags,
        &timestamp,
        0,  # output bus
        <cf.UInt32>num_frames,
        &buffer_list
    )

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioUnitRender"))

    return buffer_size


# AudioUnit constant getter functions
def get_audio_unit_type_output():
    """Get the output type for an audio unit"""
    return at.kAudioUnitType_Output

def get_audio_component_type_music_device():
    """Get the music device type for an audio unit"""
    return at.kAudioUnitType_MusicDevice

def get_audio_unit_subtype_default_output():
    """Get the default output type for an audio unit"""
    return at.kAudioUnitSubType_DefaultOutput

def get_audio_unit_manufacturer_apple():
    """Get the Apple manufacturer for an audio unit"""
    return at.kAudioUnitManufacturer_Apple

def get_audio_unit_property_stream_format():
    """Get the stream format for an audio unit"""
    return at.kAudioUnitProperty_StreamFormat

def get_audio_unit_property_set_render_callback():
    """Get the set render callback for an audio unit"""
    return at.kAudioUnitProperty_SetRenderCallback

def get_audio_unit_scope_input():
    """Get the input scope for an audio unit"""
    return at.kAudioUnitScope_Input

def get_audio_unit_scope_output():
    """Get the output scope for an audio unit"""
    return at.kAudioUnitScope_Output

def get_audio_unit_scope_global():
    """Get the global scope for an audio unit"""
    return at.kAudioUnitScope_Global

def get_linear_pcm_format_flag_is_non_interleaved():
    """Get the non-interleaved flag for a linear PCM format"""
    return ca.kLinearPCMFormatFlagIsNonInterleaved


# ===== PURE CYTHON AUDIO PLAYER IMPLEMENTATION =====

# Constants for audio format
DEF SAMPLE_RATE = 44100.0
DEF CHANNELS = 2
DEF BITS_PER_CHANNEL = 32  # Float32

# Note: Link integration placeholder
# Full Link timing integration in the render callback would require C++ interop
# For now, AudioPlayer stores Link session reference but timing integration
# happens at the Python layer before/after audio operations

# Atomics for fields shared between Python and the CoreAudio IO thread.
cdef extern from *:
    """
    #include <stdint.h>
    /* Player/recorder state word: bits 0-31 frame position, bit 32 active flag. */
    #define STATE_ACTIVE ((uint64_t)1 << 32)
    #define STATE_FRAME_MASK ((uint64_t)0xFFFFFFFFu)
    static inline uint64_t _at_load_u64(uint64_t *p){ return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
    static inline void _at_store_u64(uint64_t *p, uint64_t v){ __atomic_store_n(p, v, __ATOMIC_RELEASE); }
    static inline uint64_t _at_and_u64(uint64_t *p, uint64_t v){ return __atomic_fetch_and(p, v, __ATOMIC_ACQ_REL); }
    /* On failure *expected receives the current value. */
    static inline int _at_cas_u64(uint64_t *p, uint64_t *expected, uint64_t desired){
        return __atomic_compare_exchange_n(p, expected, desired, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE); }
    static inline unsigned char _at_load_u8(unsigned char *p){ return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
    static inline void _at_store_u8(unsigned char *p, unsigned char v){ __atomic_store_n(p, v, __ATOMIC_RELEASE); }
    static inline int32_t _at_load_i32(int32_t *p){ return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
    static inline void _at_store_i32(int32_t *p, int32_t v){ __atomic_store_n(p, v, __ATOMIC_RELEASE); }
    """
    const cf.UInt64 STATE_ACTIVE
    const cf.UInt64 STATE_FRAME_MASK
    cf.UInt64 _at_load_u64(cf.UInt64 *p) nogil
    void _at_store_u64(cf.UInt64 *p, cf.UInt64 v) nogil
    cf.UInt64 _at_and_u64(cf.UInt64 *p, cf.UInt64 v) nogil
    bint _at_cas_u64(cf.UInt64 *p, cf.UInt64 *expected, cf.UInt64 desired) nogil
    cf.Boolean _at_load_u8(cf.Boolean *p) nogil
    void _at_store_u8(cf.Boolean *p, cf.Boolean v) nogil
    cf.OSStatus _at_load_i32(cf.OSStatus *p) nogil
    void _at_store_i32(cf.OSStatus *p, cf.OSStatus v) nogil


# Audio player state structure. buffer_list and total_frames change only while
# the output unit is stopped. Position and play flag share one atomic word, so
# the callback commits both with one CAS and any Python write in between wins.
cdef struct AudioPlayerData:
    ca.AudioBufferList* buffer_list
    cf.UInt32 total_frames
    cf.UInt64 state
    cf.Boolean loop

# Render callback function
# Optimized with block memcpy instead of frame-by-frame loop for 2-5x performance gain
cdef cf.OSStatus audio_player_render_callback(
    void* user_data,
    at.AudioUnitRenderActionFlags* action_flags,
    const ca.AudioTimeStamp* time_stamp,
    cf.UInt32 bus_number,
    cf.UInt32 num_frames,
    ca.AudioBufferList* io_data
) noexcept nogil:
    """Render callback that provides audio data to the output unit

    Note: Link timing integration would require C++ interop in this callback.
    For synchronized playback, Link state can be queried from Python layer
    before starting playback to align timing.

    Optimization: Uses block memcpy for contiguous frame copying instead of
    per-frame loop, significantly reducing overhead for real-time audio.
    """
    cdef AudioPlayerData* player_data
    cdef cf.UInt32 current_frame
    cdef cf.UInt64 start_state
    cdef bint ended = False
    cdef cf.UInt32 max_frames
    cdef cf.Float32* output_data
    cdef cf.Float32* input_data
    cdef cf.UInt32 buffer_idx
    cdef cf.UInt32 frames_available
    cdef cf.UInt32 frames_to_copy
    cdef cf.UInt32 output_offset
    cdef size_t bytes_to_copy

    if user_data == NULL or io_data == NULL:
        return 0  # noErr

    player_data = <AudioPlayerData*>user_data

    # Clear output buffers first
    for buffer_idx in range(io_data.mNumberBuffers):
        memset(io_data.mBuffers[buffer_idx].mData, 0, io_data.mBuffers[buffer_idx].mDataByteSize)

    # Check if we have data and are playing
    start_state = _at_load_u64(&player_data.state)
    if not (start_state & STATE_ACTIVE) or player_data.buffer_list == NULL or player_data.total_frames == 0:
        return 0  # Return silence

    current_frame = <cf.UInt32>(start_state & STATE_FRAME_MASK)
    max_frames = player_data.total_frames

    output_data = <cf.Float32*>io_data.mBuffers[0].mData
    input_data = <cf.Float32*>player_data.buffer_list.mBuffers[0].mData

    # Track output position for handling loop wraparound
    output_offset = 0

    while output_offset < num_frames:
        # Handle end of audio
        if current_frame >= max_frames:
            if _at_load_u8(&player_data.loop):
                current_frame = 0  # Loop back to start
            else:
                ended = True
                break  # Stop playing, remaining buffer already zeroed

        # Calculate how many contiguous frames we can copy
        frames_available = max_frames - current_frame
        frames_to_copy = num_frames - output_offset

        # Don't copy more than available
        if frames_to_copy > frames_available:
            frames_to_copy = frames_available

        # Block copy: 2 channels (stereo) * sizeof(Float32) = 8 bytes per frame
        bytes_to_copy = <size_t>(frames_to_copy * 2 * sizeof(cf.Float32))
        memcpy(
            &output_data[output_offset * 2],      # Destination: output buffer at current offset
            &input_data[current_frame * 2],       # Source: input buffer at current frame
            bytes_to_copy
        )

        current_frame += frames_to_copy
        output_offset += frames_to_copy

    # A failed CAS means Python changed the state mid-callback; its value stands.
    _at_cas_u64(&player_data.state, &start_state,
                <cf.UInt64>current_frame | (<cf.UInt64>0 if ended else STATE_ACTIVE))

    return 0  # noErr


cdef class AudioPlayer:
    """Pure Cython audio player using AudioUnit for playback

    Supports optional Ableton Link integration for tempo-synchronized playback.
    Link timing is handled at the Python layer before starting playback.
    """
    cdef AudioPlayerData player_data
    cdef at.AudioUnit output_unit
    cdef bint initialized
    cdef object _link_session_ref  # Keep Python reference to prevent GC

    def __init__(self, link_session=None):
        """Initialize the AudioPlayer

        Args:
            link_session: Optional LinkSession instance for tempo synchronization
        """
        memset(&self.player_data, 0, sizeof(AudioPlayerData))
        self.output_unit = NULL
        self.initialized = False
        self._link_session_ref = link_session

    def load_file(self, str file_path):
        """Load an audio file for playback using ExtAudioFile"""
        # Declare all C variables at the beginning
        cdef bytes path_bytes = file_path.encode('utf-8')
        cdef cf.CFURLRef url_ref
        cdef at.ExtAudioFileRef audio_file
        cdef cf.OSStatus status
        cdef at.AudioStreamBasicDescription file_format
        cdef at.AudioStreamBasicDescription client_format
        cdef cf.UInt32 size
        cdef cf.SInt64 file_length_frames
        cdef cf.UInt32 bytes_per_buffer
        cdef ca.AudioBufferList* buffer_list
        cdef cf.UInt32 read_frames = 0
        cdef cf.UInt32 frames_to_read
        cdef ca.AudioBufferList temp_buffer_list

        url_ref = cf.CFURLCreateFromFileSystemRepresentation(
            cf.kCFAllocatorDefault,
            <const cf.UInt8*>path_bytes,
            len(path_bytes),
            False
        )

        if url_ref == NULL:
            raise ValueError(f"Could not create URL for file: {file_path}")

        # Open audio file
        status = at.ExtAudioFileOpenURL(url_ref, &audio_file)
        cf.CFRelease(url_ref)

        if status != 0:
            raise RuntimeError(f"Could not open audio file: {status}")

        try:
            # Get file format
            size = sizeof(file_format)
            status = at.ExtAudioFileGetProperty(
                audio_file,
                at.kExtAudioFileProperty_FileDataFormat,
                &size,
                &file_format
            )
            if status != 0:
                raise RuntimeError(f"Could not get file format: {status}")

            # Set client format (what we want the data converted to)
            client_format.mSampleRate = SAMPLE_RATE
            client_format.mFormatID = ca.kAudioFormatLinearPCM
            client_format.mFormatFlags = ca.kLinearPCMFormatFlagIsFloat
            client_format.mBytesPerPacket = sizeof(cf.Float32) * CHANNELS
            client_format.mFramesPerPacket = 1
            client_format.mBytesPerFrame = CHANNELS * sizeof(cf.Float32)
            client_format.mChannelsPerFrame = CHANNELS
            client_format.mBitsPerChannel = BITS_PER_CHANNEL
            client_format.mReserved = 0

            status = at.ExtAudioFileSetProperty(
                audio_file,
                at.kExtAudioFileProperty_ClientDataFormat,
                sizeof(client_format),
                &client_format
            )
            if status != 0:
                raise RuntimeError(f"Could not set client format: {status}")

            # Get file length in frames
            size = sizeof(file_length_frames)
            status = at.ExtAudioFileGetProperty(
                audio_file,
                at.kExtAudioFileProperty_FileLengthFrames,
                &size,
                &file_length_frames
            )
            if status != 0:
                raise RuntimeError(f"Could not get file length: {status}")

            # Account for sample rate conversion
            file_length_frames = <cf.SInt64>(file_length_frames * (SAMPLE_RATE / file_format.mSampleRate))

            # Allocate buffer for audio data
            bytes_per_buffer = client_format.mBytesPerFrame * <cf.UInt32>file_length_frames

            # Allocate AudioBufferList
            buffer_list = <ca.AudioBufferList*>malloc(
                sizeof(ca.AudioBufferList) + 0 * sizeof(ca.AudioBuffer)  # Single buffer
            )
            if buffer_list == NULL:
                raise MemoryError("Could not allocate AudioBufferList")

            buffer_list.mNumberBuffers = 1
            buffer_list.mBuffers[0].mData = malloc(bytes_per_buffer)
            if buffer_list.mBuffers[0].mData == NULL:
                free(buffer_list)
                raise MemoryError("Could not allocate audio buffer")

            memset(buffer_list.mBuffers[0].mData, 0, bytes_per_buffer)
            buffer_list.mBuffers[0].mDataByteSize = bytes_per_buffer
            buffer_list.mBuffers[0].mNumberChannels = client_format.mChannelsPerFrame

            # Read audio data in chunks
            read_frames = 0
            while read_frames < <cf.UInt32>file_length_frames:
                frames_to_read = <cf.UInt32>file_length_frames - read_frames
                if frames_to_read > 16384:
                    frames_to_read = 16384  # Read in chunks

                # Setup temporary buffer list for this chunk
                temp_buffer_list.mNumberBuffers = 1
                temp_buffer_list.mBuffers[0].mNumberChannels = client_format.mChannelsPerFrame
                temp_buffer_list.mBuffers[0].mData = <char*>buffer_list.mBuffers[0].mData + (read_frames * client_format.mBytesPerFrame)
                temp_buffer_list.mBuffers[0].mDataByteSize = frames_to_read * client_format.mBytesPerFrame

                status = at.ExtAudioFileRead(audio_file, &frames_to_read, &temp_buffer_list)
                if frames_to_read == 0:
                    break

                read_frames += frames_to_read

            # The render callback reads buffer_list; stop it before freeing.
            if self.initialized:
                status = at.AudioOutputUnitStop(self.output_unit)
                if status != 0:
                    raise RuntimeError(f"Could not stop AudioUnit before reload: {status}")

            # Clean up old buffer if exists
            if self.player_data.buffer_list != NULL:
                if self.player_data.buffer_list.mBuffers[0].mData != NULL:
                    free(self.player_data.buffer_list.mBuffers[0].mData)
                free(self.player_data.buffer_list)

            # Set up player data
            self.player_data.buffer_list = buffer_list
            self.player_data.total_frames = read_frames
            _at_store_u64(&self.player_data.state, 0)
            _at_store_u8(&self.player_data.loop, False)

        finally:
            at.ExtAudioFileDispose(audio_file)

        return 0  # noErr

    def setup_output(self):
        """Setup the audio output unit"""
        cdef at.AudioComponentDescription output_desc
        cdef at.AudioComponent comp
        cdef cf.OSStatus status

        # Find default output AudioComponent
        output_desc.componentType = at.kAudioUnitType_Output
        output_desc.componentSubType = at.kAudioUnitSubType_DefaultOutput
        output_desc.componentManufacturer = at.kAudioUnitManufacturer_Apple
        output_desc.componentFlags = 0
        output_desc.componentFlagsMask = 0

        comp = at.AudioComponentFindNext(NULL, &output_desc)
        if comp == NULL:
            raise RuntimeError("Cannot find default output AudioComponent")

        # Create AudioUnit instance
        status = at.AudioComponentInstanceNew(comp, &self.output_unit)
        if status != 0:
            raise RuntimeError(f"Could not create AudioUnit instance: {status}")

        # Set stream format
        cdef at.AudioStreamBasicDescription stream_format
        stream_format.mSampleRate = SAMPLE_RATE
        stream_format.mFormatID = ca.kAudioFormatLinearPCM
        stream_format.mFormatFlags = ca.kLinearPCMFormatFlagIsFloat
        stream_format.mBytesPerPacket = sizeof(cf.Float32) * CHANNELS
        stream_format.mFramesPerPacket = 1
        stream_format.mBytesPerFrame = CHANNELS * sizeof(cf.Float32)
        stream_format.mChannelsPerFrame = CHANNELS
        stream_format.mBitsPerChannel = BITS_PER_CHANNEL
        stream_format.mReserved = 0

        status = at.AudioUnitSetProperty(
            self.output_unit,
            at.kAudioUnitProperty_StreamFormat,
            at.kAudioUnitScope_Input,
            0,
            &stream_format,
            sizeof(stream_format)
        )
        if status != 0:
            raise RuntimeError(f"Could not set stream format: {status}")

        # Set render callback
        cdef at.AURenderCallbackStruct callback_struct
        callback_struct.inputProc = audio_player_render_callback
        callback_struct.inputProcRefCon = &self.player_data

        status = at.AudioUnitSetProperty(
            self.output_unit,
            at.kAudioUnitProperty_SetRenderCallback,
            at.kAudioUnitScope_Global,
            0,
            &callback_struct,
            sizeof(callback_struct)
        )
        if status != 0:
            raise RuntimeError(f"Could not set render callback: {status}")

        # Initialize AudioUnit
        status = at.AudioUnitInitialize(self.output_unit)
        if status != 0:
            raise RuntimeError(f"Could not initialize AudioUnit: {status}")

        self.initialized = True
        return 0  # noErr

    def start(self):
        """Start audio playback"""
        if not self.initialized:
            raise RuntimeError("AudioPlayer not initialized. Call setup_output() first.")

        _at_store_u64(&self.player_data.state, STATE_ACTIVE)

        cdef cf.OSStatus status = at.AudioOutputUnitStart(self.output_unit)
        if status != 0:
            _at_and_u64(&self.player_data.state, ~STATE_ACTIVE)
            raise RuntimeError(f"Could not start AudioUnit: {status}")

        return 0  # noErr

    def play(self):
        """Start audio playback (alias for start())"""
        return self.start()

    def stop(self):
        """Stop audio playback"""
        if not self.initialized:
            return 0  # noErr

        _at_and_u64(&self.player_data.state, ~STATE_ACTIVE)

        cdef cf.OSStatus status = at.AudioOutputUnitStop(self.output_unit)
        if status != 0:
            raise RuntimeError(f"Could not stop AudioUnit: {status}")

        return 0  # noErr

    def set_looping(self, bint loop):
        """Enable/disable looping playback"""
        _at_store_u8(&self.player_data.loop, loop)

    def reset_playback(self):
        """Reset playback to beginning"""
        cdef cf.UInt64 old = _at_load_u64(&self.player_data.state)
        while not _at_cas_u64(&self.player_data.state, &old, old & STATE_ACTIVE):
            pass

    def is_playing(self):
        """Check if audio is currently playing"""
        return bool(_at_load_u64(&self.player_data.state) & STATE_ACTIVE)

    def get_progress(self):
        """Get current playback progress as a float (0.0 to 1.0)"""
        if self.player_data.total_frames == 0:
            return 0.0
        return <float>(_at_load_u64(&self.player_data.state) & STATE_FRAME_MASK) / <float>self.player_data.total_frames

    @property
    def link_session(self):
        """Get the Link session if one was provided"""
        return self._link_session_ref

    def get_link_timing(self, quantum=4.0):
        """Get current Link timing information (if Link session is attached)

        Args:
            quantum: Beat quantum (default 4.0 for 4/4 time)

        Returns:
            dict with keys: tempo, beat, phase, is_playing
            or None if no Link session attached
        """
        if self._link_session_ref is None:
            return None

        # Query Link session from Python layer
        state = self._link_session_ref.capture_app_session_state()
        current_time = self._link_session_ref.clock.micros()

        return {
            'tempo': state.tempo,
            'beat': state.beat_at_time(current_time, quantum),
            'phase': state.phase_at_time(current_time, quantum),
            'is_playing': state.is_playing
        }

    def __dealloc__(self):
        """Clean up resources when the object is destroyed"""
        if self.initialized and self.output_unit != NULL:
            at.AudioOutputUnitStop(self.output_unit)
            at.AudioUnitUninitialize(self.output_unit)
            at.AudioComponentInstanceDispose(self.output_unit)

        if self.player_data.buffer_list != NULL:
            if self.player_data.buffer_list.mBuffers[0].mData != NULL:
                free(self.player_data.buffer_list.mBuffers[0].mData)
            free(self.player_data.buffer_list)
            self.player_data.buffer_list = NULL


# Audio recorder state structure
cdef struct AudioRecorderData:
    cf.Float32* buffer
    cf.UInt32 buffer_size_frames
    cf.UInt64 state          # frame and recording flag; see STATE_ACTIVE
    cf.UInt32 sample_rate
    cf.UInt32 channels


cdef inline cf.UInt32 _recorded_frames(AudioRecorderData* d) noexcept nogil:
    return <cf.UInt32>(_at_load_u64(&d.state) & STATE_FRAME_MASK)

# Number of audio queue buffers for recording
DEF NUM_RECORD_BUFFERS = 3
DEF RECORD_BUFFER_DURATION_SECONDS = 0.1  # 100ms per buffer

# Audio queue input callback for recording
cdef void audio_recorder_input_callback(
    void* user_data,
    at.AudioQueueRef queue,
    at.AudioQueueBufferRef buffer,
    const at.AudioTimeStamp* start_time,
    at.UInt32 num_packet_descriptions,
    const at.AudioStreamPacketDescription* packet_descs
) noexcept nogil:
    """Input callback that receives audio data from the microphone"""
    cdef AudioRecorderData* recorder_data
    cdef cf.UInt32 frames_available
    cdef cf.UInt32 frames_to_copy
    cdef cf.UInt32 buffer_frames
    cdef cf.Float32* input_data
    cdef size_t bytes_to_copy
    cdef cf.UInt64 start_state
    cdef cf.UInt32 current_frame
    cdef bint full

    if user_data == NULL or buffer == NULL:
        # Re-enqueue the buffer and return
        at.AudioQueueEnqueueBuffer(queue, buffer, 0, NULL)
        return

    recorder_data = <AudioRecorderData*>user_data

    start_state = _at_load_u64(&recorder_data.state)
    if not (start_state & STATE_ACTIVE) or recorder_data.buffer == NULL:
        # Re-enqueue the buffer and return
        at.AudioQueueEnqueueBuffer(queue, buffer, 0, NULL)
        return

    # Calculate frames in this buffer
    buffer_frames = buffer.mAudioDataByteSize // (sizeof(cf.Float32) * recorder_data.channels)
    input_data = <cf.Float32*>buffer.mAudioData

    # Calculate how many frames we can still store
    current_frame = <cf.UInt32>(start_state & STATE_FRAME_MASK)
    frames_available = recorder_data.buffer_size_frames - current_frame
    frames_to_copy = buffer_frames
    if frames_to_copy > frames_available:
        frames_to_copy = frames_available

    if frames_to_copy > 0:
        # Copy audio data to our buffer
        bytes_to_copy = <size_t>(frames_to_copy * recorder_data.channels * sizeof(cf.Float32))
        memcpy(
            &recorder_data.buffer[current_frame * recorder_data.channels],
            input_data,
            bytes_to_copy
        )
        current_frame += frames_to_copy

    # Commit frame and flag together; a failed CAS means Python restarted or
    # stopped meanwhile, and its state stands.
    full = current_frame >= recorder_data.buffer_size_frames
    if _at_cas_u64(&recorder_data.state, &start_state,
                   <cf.UInt64>current_frame | (<cf.UInt64>0 if full else STATE_ACTIVE)) and full:
        return  # buffer full: stop feeding the queue
    at.AudioQueueEnqueueBuffer(queue, buffer, 0, NULL)


# ============================================================================
# Lock-free SPSC ring buffer (shared by capture, playback, and loopback)
# ============================================================================

cdef extern from *:
    """
    #include <stddef.h>
    /* Acquire/release/relaxed atomics on the ring cursors. One writer per
       cursor, so no CAS is needed -- this keeps the audio-thread path
       lock-free and wait-free. */
    static inline size_t _rb_load_acq(size_t *p){ return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
    static inline size_t _rb_load_rlx(size_t *p){ return __atomic_load_n(p, __ATOMIC_RELAXED); }
    static inline void   _rb_store_rel(size_t *p, size_t v){ __atomic_store_n(p, v, __ATOMIC_RELEASE); }
    """
    size_t _rb_load_acq(size_t *p) nogil
    size_t _rb_load_rlx(size_t *p) nogil
    void   _rb_store_rel(size_t *p, size_t v) nogil


ctypedef struct RingBuffer:
    cf.Float32* buf
    size_t capacity          # float32 slots, power of two
    size_t mask              # capacity - 1
    size_t write             # producer cursor, monotonic
    char   _pad[64]          # separate cache line: avoid producer/consumer false sharing
    size_t read              # consumer cursor, monotonic
    size_t overruns          # producer-only counter (advisory)
    size_t underruns         # consumer-only counter (advisory)


cdef size_t _next_pow2(size_t n) noexcept nogil:
    cdef size_t p = 1
    while p < n:
        p <<= 1
    return p


cdef size_t ring_push(RingBuffer* r, const cf.Float32* src, size_t n) noexcept nogil:
    """Copy up to n float32 elements into the ring. Returns the count written."""
    cdef size_t w = _rb_load_rlx(&r.write)   # sole writer -> relaxed
    cdef size_t rd = _rb_load_acq(&r.read)   # observe consumer progress
    cdef size_t free_slots = r.capacity - (w - rd)
    cdef size_t off, first
    if n > free_slots:
        r.overruns += n - free_slots
        n = free_slots
    if n == 0:
        return 0
    off = w & r.mask
    first = r.capacity - off
    if first > n:
        first = n
    memcpy(r.buf + off, src, first * sizeof(cf.Float32))
    if n > first:
        memcpy(r.buf, src + first, (n - first) * sizeof(cf.Float32))
    _rb_store_rel(&r.write, w + n)           # publish data
    return n


cdef size_t ring_pop(RingBuffer* r, cf.Float32* dst, size_t n) noexcept nogil:
    """Copy up to n float32 elements out of the ring. Returns the count read."""
    cdef size_t rd = _rb_load_rlx(&r.read)   # sole reader -> relaxed
    cdef size_t w = _rb_load_acq(&r.write)   # observe producer data
    cdef size_t avail = w - rd
    cdef size_t off, first
    if n > avail:
        r.underruns += n - avail
        n = avail
    if n == 0:
        return 0
    off = rd & r.mask
    first = r.capacity - off
    if first > n:
        first = n
    memcpy(dst, r.buf + off, first * sizeof(cf.Float32))
    if n > first:
        memcpy(dst + first, r.buf, (n - first) * sizeof(cf.Float32))
    _rb_store_rel(&r.read, rd + n)
    return n


cdef class AudioRingBuffer:
    """Single-producer/single-consumer lock-free ring of float32 samples.

    The producer and consumer may run on different real-time threads with no
    lock and no allocation. push/pop from Python (``push_floats``/``pop_into``)
    are for feeder/drain worker threads; the audio-thread path uses the C-level
    ring_push/ring_pop against ``ptr()``.

    ``overruns``/``underruns`` count the per-call shortfall in float32 elements:
    a push that cannot fit everything adds the remainder to ``overruns``; a pop
    that cannot fill the request adds the remainder to ``underruns``. This is the
    right metric for the one-shot audio-thread callbacks (a full ring on capture
    is genuine sample loss). A Python feeder that retries a rejected push should
    check free space first, or the counter will include samples it later wrote.
    """
    cdef RingBuffer* _r

    def __cinit__(self, int frames=8192, int channels=2):
        cdef size_t cap
        if frames < 1 or channels < 1:
            raise ValueError("frames and channels must be >= 1")
        cap = _next_pow2(<size_t>frames * <size_t>channels)
        self._r = <RingBuffer*>malloc(sizeof(RingBuffer))
        if self._r == NULL:
            raise MemoryError("Could not allocate ring buffer")
        memset(self._r, 0, sizeof(RingBuffer))
        self._r.buf = <cf.Float32*>malloc(cap * sizeof(cf.Float32))
        if self._r.buf == NULL:
            free(self._r)
            self._r = NULL
            raise MemoryError("Could not allocate ring storage")
        self._r.capacity = cap
        self._r.mask = cap - 1

    cdef RingBuffer* ptr(self) noexcept nogil:
        return self._r

    @property
    def capacity(self):
        return int(self._r.capacity) if self._r != NULL else 0

    @property
    def overruns(self):
        return int(self._r.overruns) if self._r != NULL else 0

    @property
    def underruns(self):
        return int(self._r.underruns) if self._r != NULL else 0

    def available(self):
        """Elements currently available to read (advisory)."""
        if self._r == NULL:
            return 0
        return int(_rb_load_acq(&self._r.write) - _rb_load_rlx(&self._r.read))

    def push_floats(self, float[::1] data not None):
        """Push interleaved float32 (for a feeder thread). Returns elements written."""
        if self._r == NULL or data.shape[0] == 0:
            return 0
        return int(ring_push(self._r, &data[0], <size_t>data.shape[0]))

    def push_bytes(self, const unsigned char[::1] data not None):
        """Push raw float32-interleaved bytes. Returns float32 elements written."""
        cdef size_t n = <size_t>data.shape[0] // sizeof(cf.Float32)
        if self._r == NULL or n == 0:
            return 0
        return int(ring_push(self._r, <const cf.Float32*>&data[0], n))

    def pop_into(self, float[::1] out not None):
        """Pop into a preallocated float32 buffer (for a drain thread). Returns elements read."""
        if self._r == NULL or out.shape[0] == 0:
            return 0
        return int(ring_pop(self._r, &out[0], <size_t>out.shape[0]))

    def __dealloc__(self):
        if self._r != NULL:
            if self._r.buf != NULL:
                free(self._r.buf)
            free(self._r)
            self._r = NULL


# Control blocks passed to the audio-thread callbacks as refcon. They are plain
# C structs (not Python objects) so the callbacks stay fully nogil.
ctypedef struct InputControl:
    at.AudioUnit unit
    RingBuffer*  ring
    void*        scratch
    cf.UInt32    scratch_bytes
    cf.UInt32    channels
    cf.OSStatus  last_status


ctypedef struct OutputControl:
    RingBuffer*  ring
    cf.UInt32    channels


cdef cf.OSStatus ring_input_callback(
    void* user_data,
    at.AudioUnitRenderActionFlags* action_flags,
    const ca.AudioTimeStamp* time_stamp,
    cf.UInt32 bus_number,
    cf.UInt32 num_frames,
    ca.AudioBufferList* io_data
) noexcept nogil:
    """Capture callback: render into scratch, push to the ring. No GIL, no Python."""
    cdef InputControl* c = <InputControl*>user_data
    cdef ca.AudioBufferList bl
    cdef cf.UInt32 needed
    cdef cf.OSStatus status
    if c == NULL or c.scratch == NULL:
        return 0
    needed = num_frames * c.channels * <cf.UInt32>sizeof(cf.Float32)
    if needed == 0 or needed > c.scratch_bytes:
        return 0
    bl.mNumberBuffers = 1
    bl.mBuffers[0].mNumberChannels = c.channels
    bl.mBuffers[0].mDataByteSize = needed
    bl.mBuffers[0].mData = c.scratch
    status = at.AudioUnitRender(c.unit, action_flags, time_stamp,
                                bus_number, num_frames, &bl)
    if status != 0:
        _at_store_i32(&c.last_status, status)
        return 0
    ring_push(c.ring, <cf.Float32*>c.scratch, <size_t>(num_frames * c.channels))
    return 0


cdef cf.OSStatus ring_output_callback(
    void* user_data,
    at.AudioUnitRenderActionFlags* action_flags,
    const ca.AudioTimeStamp* time_stamp,
    cf.UInt32 bus_number,
    cf.UInt32 num_frames,
    ca.AudioBufferList* io_data
) noexcept nogil:
    """Render callback: pop from the ring, zero-fill on underrun. No GIL, no Python."""
    cdef OutputControl* c = <OutputControl*>user_data
    cdef cf.Float32* dst
    cdef size_t want, got
    if c == NULL or io_data == NULL or io_data.mNumberBuffers == 0:
        return 0
    if io_data.mBuffers[0].mData == NULL:
        return 0
    dst = <cf.Float32*>io_data.mBuffers[0].mData
    want = <size_t>(num_frames * c.channels)
    got = ring_pop(c.ring, dst, want)
    if got < want:
        memset(dst + got, 0, (want - got) * sizeof(cf.Float32))
    return 0


# ============================================================================
# Real-time audio output stream (generator-driven)
# ============================================================================


cdef void _fill_output_stream(AudioOutputStreamImpl stream, cf.UInt32 num_frames,
                              ca.AudioBufferList* io_data) noexcept:
    """Fill the output buffer from the stream's Python generator (holds GIL).

    The generator receives the frame count and must return num_frames*channels
    float32 interleaved samples as bytes or a C-contiguous buffer (e.g. a NumPy
    float32 array). Short or missing data leaves the remainder as silence.
    """
    cdef cf.UInt32 needed = num_frames * <cf.UInt32>stream._channels * <cf.UInt32>sizeof(cf.Float32)
    cdef const unsigned char[::1] mv
    cdef cf.UInt32 avail

    generator = stream._generator
    if generator is None or io_data == NULL:
        return
    if io_data.mNumberBuffers == 0 or io_data.mBuffers[0].mData == NULL:
        return

    try:
        data = generator(<int>num_frames)
    except BaseException:
        stream._error = True
        return
    if data is None:
        return

    try:
        mv = memoryview(data).cast('B')
    except BaseException:
        return

    avail = <cf.UInt32>mv.shape[0]
    if avail == 0:
        return
    if avail > needed:
        avail = needed
    memcpy(io_data.mBuffers[0].mData, &mv[0], avail)


cdef cf.OSStatus output_stream_render_callback(
    void* user_data,
    at.AudioUnitRenderActionFlags* action_flags,
    const ca.AudioTimeStamp* time_stamp,
    cf.UInt32 bus_number,
    cf.UInt32 num_frames,
    ca.AudioBufferList* io_data
) noexcept nogil:
    """Render callback: zero the buffer, then let the Python generator fill it."""
    cdef cf.UInt32 b
    if io_data == NULL:
        return 0
    for b in range(io_data.mNumberBuffers):
        if io_data.mBuffers[b].mData != NULL:
            memset(io_data.mBuffers[b].mData, 0, io_data.mBuffers[b].mDataByteSize)
    if user_data == NULL:
        return 0
    with gil:
        _fill_output_stream(<AudioOutputStreamImpl>user_data, num_frames, io_data)
    return 0


cdef class AudioOutputStreamImpl:
    """Real-time output stream that pulls audio from a Python generator.

    The generator runs on the CoreAudio render thread under the GIL, so this is
    best-effort real time -- suitable for tone/synthesis generation, not
    hard-real-time low-latency work. The output format is interleaved float32.
    """
    cdef at.AudioUnit output_unit
    cdef object _generator
    cdef int _channels
    cdef double _sample_rate
    cdef bint _initialized
    cdef bint _active
    cdef bint _error
    cdef OutputControl* _octl
    cdef object _ring_obj

    def __cinit__(self):
        self.output_unit = NULL
        self._generator = None
        self._channels = 2
        self._sample_rate = 44100.0
        self._initialized = False
        self._active = False
        self._error = False
        self._octl = NULL
        self._ring_obj = None

    cdef void _create_output_unit(self, double sample_rate, int channels) except *:
        """Create the Default Output unit and set the interleaved float32 format."""
        cdef at.AudioComponentDescription desc
        cdef at.AudioComponent comp
        cdef cf.OSStatus status
        cdef at.AudioStreamBasicDescription fmt

        desc.componentType = at.kAudioUnitType_Output
        desc.componentSubType = at.kAudioUnitSubType_DefaultOutput
        desc.componentManufacturer = at.kAudioUnitManufacturer_Apple
        desc.componentFlags = 0
        desc.componentFlagsMask = 0
        comp = at.AudioComponentFindNext(NULL, &desc)
        if comp == NULL:
            raise RuntimeError("Cannot find default output AudioComponent")
        status = at.AudioComponentInstanceNew(comp, &self.output_unit)
        if status != 0:
            raise RuntimeError(f"Could not create output AudioUnit: {status}")

        fmt.mSampleRate = sample_rate
        fmt.mFormatID = ca.kAudioFormatLinearPCM
        fmt.mFormatFlags = ca.kLinearPCMFormatFlagIsFloat
        fmt.mBytesPerPacket = <cf.UInt32>(sizeof(cf.Float32) * channels)
        fmt.mFramesPerPacket = 1
        fmt.mBytesPerFrame = <cf.UInt32>(sizeof(cf.Float32) * channels)
        fmt.mChannelsPerFrame = <cf.UInt32>channels
        fmt.mBitsPerChannel = 32
        fmt.mReserved = 0
        status = at.AudioUnitSetProperty(
            self.output_unit, at.kAudioUnitProperty_StreamFormat,
            at.kAudioUnitScope_Input, 0, &fmt, sizeof(fmt))
        if status != 0:
            raise RuntimeError(f"Could not set stream format: {status}")

    def setup_direct(self, AudioRingBuffer ring not None,
                     double sample_rate=44100.0, int channels=2):
        """Feed the output from a ring buffer via a nogil callback (no Python).

        Used for zero-GIL loopback: the render thread pops directly from the
        shared ring with no generator call.
        """
        cdef at.AURenderCallbackStruct cb
        cdef cf.OSStatus status
        if channels < 1:
            raise ValueError("channels must be >= 1")

        self._sample_rate = sample_rate
        self._channels = channels
        self._create_output_unit(sample_rate, channels)

        self._octl = <OutputControl*>malloc(sizeof(OutputControl))
        if self._octl == NULL:
            raise MemoryError("Could not allocate OutputControl")
        self._octl.ring = ring.ptr()
        self._octl.channels = <cf.UInt32>channels
        self._ring_obj = ring  # keep the ring alive while this unit runs

        cb.inputProc = ring_output_callback
        cb.inputProcRefCon = <void*>self._octl
        status = at.AudioUnitSetProperty(
            self.output_unit, at.kAudioUnitProperty_SetRenderCallback,
            at.kAudioUnitScope_Global, 0, &cb, sizeof(cb))
        if status != 0:
            raise RuntimeError(f"Could not set render callback: {status}")

        status = at.AudioUnitInitialize(self.output_unit)
        if status != 0:
            raise RuntimeError(f"Could not initialize output AudioUnit: {status}")
        self._initialized = True

    def setup(self, generator, double sample_rate=44100.0, int channels=2):
        """Create the output unit, set the format, and install the generator callback."""
        cdef at.AURenderCallbackStruct cb
        cdef cf.OSStatus status

        if generator is None:
            raise ValueError("generator is required")
        if channels < 1:
            raise ValueError("channels must be >= 1")

        self._generator = generator
        self._sample_rate = sample_rate
        self._channels = channels
        self._error = False

        self._create_output_unit(sample_rate, channels)

        cb.inputProc = output_stream_render_callback
        cb.inputProcRefCon = <void*>self
        status = at.AudioUnitSetProperty(
            self.output_unit, at.kAudioUnitProperty_SetRenderCallback,
            at.kAudioUnitScope_Global, 0, &cb, sizeof(cb))
        if status != 0:
            raise RuntimeError(f"Could not set render callback: {status}")

        status = at.AudioUnitInitialize(self.output_unit)
        if status != 0:
            raise RuntimeError(f"Could not initialize output AudioUnit: {status}")
        self._initialized = True

    def start(self):
        """Start pulling audio from the generator."""
        cdef cf.OSStatus status
        if not self._initialized:
            raise RuntimeError("Output stream not set up")
        status = at.AudioOutputUnitStart(self.output_unit)
        if status != 0:
            raise RuntimeError(f"Could not start output stream: {status}")
        self._active = True

    def stop(self):
        """Stop pulling audio."""
        cdef at.AudioUnit u
        if not self._initialized or not self._active:
            return
        # Release the GIL: AudioOutputUnitStop waits for the in-flight render
        # callback to return, and that callback (output_stream_render_callback)
        # blocks on `with gil:`. Holding the GIL here would deadlock it.
        u = self.output_unit
        with nogil:
            at.AudioOutputUnitStop(u)
        self._active = False

    def close(self):
        """Stop and dispose the output unit."""
        cdef at.AudioUnit u
        if self.output_unit != NULL:
            # Release the GIL for the same reason as stop(): stop/uninitialize/
            # dispose each wait for any running render callback to finish, and
            # that callback needs the GIL. Null the handle first so no other
            # path re-enters teardown on the same unit.
            u = self.output_unit
            self.output_unit = NULL
            self._active = False
            with nogil:
                at.AudioOutputUnitStop(u)
                at.AudioUnitUninitialize(u)
                at.AudioComponentInstanceDispose(u)
        # The unit is stopped and disposed, so no callback can touch _octl.
        if self._octl != NULL:
            free(self._octl)
            self._octl = NULL
        self._initialized = False
        self._generator = None
        self._ring_obj = None

    @property
    def is_active(self):
        return bool(self._active)

    @property
    def had_error(self):
        return bool(self._error)

    def __dealloc__(self):
        cdef at.AudioUnit u
        if self._octl != NULL:
            free(self._octl)
            self._octl = NULL
        if self.output_unit != NULL:
            u = self.output_unit
            self.output_unit = NULL
            with nogil:
                at.AudioOutputUnitStop(u)
                at.AudioUnitUninitialize(u)
                at.AudioComponentInstanceDispose(u)


# ============================================================================
# Real-time audio input stream (capture callback -> Python)
# ============================================================================


cdef void _capture_input_stream(AudioInputStreamImpl stream,
                                 at.AudioUnitRenderActionFlags* action_flags,
                                 const ca.AudioTimeStamp* time_stamp,
                                 cf.UInt32 bus_number,
                                 cf.UInt32 num_frames) noexcept:
    """Pull captured audio via AudioUnitRender and deliver it to Python (holds GIL)."""
    cdef cf.UInt32 needed = num_frames * <cf.UInt32>stream._channels * <cf.UInt32>sizeof(cf.Float32)
    cdef ca.AudioBufferList buffer_list
    cdef cf.OSStatus status
    cdef bytes data

    if stream.input_unit == NULL or stream._capture_buffer == NULL:
        return
    if needed == 0 or needed > stream._capture_capacity:
        return  # buffer would overflow; skip this cycle

    buffer_list.mNumberBuffers = 1
    buffer_list.mBuffers[0].mNumberChannels = <cf.UInt32>stream._channels
    buffer_list.mBuffers[0].mDataByteSize = needed
    buffer_list.mBuffers[0].mData = stream._capture_buffer

    status = at.AudioUnitRender(stream.input_unit, action_flags, time_stamp,
                                bus_number, num_frames, &buffer_list)
    if status != 0:
        stream._error = True
        stream._last_status = <int>status
        return

    callback = stream._callback
    if callback is None:
        return
    data = (<char*>stream._capture_buffer)[:needed]
    try:
        callback(data, <int>num_frames)
    except BaseException:
        stream._error = True


cdef cf.OSStatus input_stream_capture_callback(
    void* user_data,
    at.AudioUnitRenderActionFlags* action_flags,
    const ca.AudioTimeStamp* time_stamp,
    cf.UInt32 bus_number,
    cf.UInt32 num_frames,
    ca.AudioBufferList* io_data
) noexcept nogil:
    """Input callback: render the captured buffer, then deliver it to Python."""
    if user_data == NULL:
        return 0
    with gil:
        _capture_input_stream(<AudioInputStreamImpl>user_data, action_flags,
                              time_stamp, bus_number, num_frames)
    return 0


cdef class AudioInputStreamImpl:
    """Real-time input stream that delivers captured audio to a Python callback.

    Uses a HAL output unit configured for input. The callback receives float32
    interleaved bytes on the CoreAudio input thread (under the GIL) -- best-effort
    real time, suitable for monitoring and loopback, not hard-real-time work.
    """
    cdef at.AudioUnit input_unit
    cdef object _callback
    cdef int _channels
    cdef double _sample_rate
    cdef bint _initialized
    cdef bint _active
    cdef bint _error
    cdef int _last_status
    cdef void* _capture_buffer
    cdef cf.UInt32 _capture_capacity
    cdef InputControl* _ctl
    cdef object _ring_obj

    def __cinit__(self):
        self.input_unit = NULL
        self._callback = None
        self._channels = 2
        self._sample_rate = 44100.0
        self._initialized = False
        self._active = False
        self._error = False
        self._last_status = 0
        self._capture_buffer = NULL
        self._capture_capacity = 0
        self._ctl = NULL
        self._ring_obj = None

    cdef void _configure_input_unit(self, long input_device_id,
                                    double sample_rate, int channels) except *:
        """Create the HAL unit, enable input, bind the device, and set the format."""
        cdef at.AudioComponentDescription desc
        cdef at.AudioComponent comp
        cdef cf.OSStatus status
        cdef at.AudioStreamBasicDescription fmt
        cdef cf.UInt32 enable
        cdef cf.UInt32 device = <cf.UInt32>input_device_id

        desc.componentType = at.kAudioUnitType_Output
        desc.componentSubType = at.kAudioUnitSubType_HALOutput
        desc.componentManufacturer = at.kAudioUnitManufacturer_Apple
        desc.componentFlags = 0
        desc.componentFlagsMask = 0
        comp = at.AudioComponentFindNext(NULL, &desc)
        if comp == NULL:
            raise RuntimeError("Cannot find HAL output AudioComponent")
        status = at.AudioComponentInstanceNew(comp, &self.input_unit)
        if status != 0:
            raise RuntimeError(f"Could not create HAL input unit: {status}")

        # Enable input on element 1, disable output on element 0.
        enable = 1
        status = at.AudioUnitSetProperty(
            self.input_unit, at.kAudioOutputUnitProperty_EnableIO,
            at.kAudioUnitScope_Input, 1, &enable, sizeof(enable))
        if status != 0:
            raise RuntimeError(f"Could not enable input: {status}")
        enable = 0
        status = at.AudioUnitSetProperty(
            self.input_unit, at.kAudioOutputUnitProperty_EnableIO,
            at.kAudioUnitScope_Output, 0, &enable, sizeof(enable))
        if status != 0:
            raise RuntimeError(f"Could not disable output: {status}")

        # Bind the capture device.
        status = at.AudioUnitSetProperty(
            self.input_unit, at.kAudioOutputUnitProperty_CurrentDevice,
            at.kAudioUnitScope_Global, 0, &device, sizeof(device))
        if status != 0:
            raise RuntimeError(f"Could not set input device: {status}")

        # Client format (interleaved float32) on the output scope of element 1.
        fmt.mSampleRate = sample_rate
        fmt.mFormatID = ca.kAudioFormatLinearPCM
        fmt.mFormatFlags = ca.kLinearPCMFormatFlagIsFloat
        fmt.mBytesPerPacket = <cf.UInt32>(sizeof(cf.Float32) * channels)
        fmt.mFramesPerPacket = 1
        fmt.mBytesPerFrame = <cf.UInt32>(sizeof(cf.Float32) * channels)
        fmt.mChannelsPerFrame = <cf.UInt32>channels
        fmt.mBitsPerChannel = 32
        fmt.mReserved = 0
        status = at.AudioUnitSetProperty(
            self.input_unit, at.kAudioUnitProperty_StreamFormat,
            at.kAudioUnitScope_Output, 1, &fmt, sizeof(fmt))
        if status != 0:
            raise RuntimeError(f"Could not set input stream format: {status}")

    def setup(self, callback, long input_device_id, double sample_rate=44100.0,
              int channels=2, int max_frames=8192):
        """Create the HAL input unit and deliver captured audio to a Python callback."""
        cdef cf.OSStatus status
        cdef at.AURenderCallbackStruct cb

        if callback is None:
            raise ValueError("callback is required")
        if channels < 1:
            raise ValueError("channels must be >= 1")
        if input_device_id <= 0:
            raise ValueError("a valid input device id is required")

        self._callback = callback
        self._sample_rate = sample_rate
        self._channels = channels
        self._error = False

        self._configure_input_unit(input_device_id, sample_rate, channels)

        cb.inputProc = input_stream_capture_callback
        cb.inputProcRefCon = <void*>self
        status = at.AudioUnitSetProperty(
            self.input_unit, at.kAudioOutputUnitProperty_SetInputCallback,
            at.kAudioUnitScope_Global, 0, &cb, sizeof(cb))
        if status != 0:
            raise RuntimeError(f"Could not set input callback: {status}")

        # Preallocate the capture buffer used inside the render callback.
        self._capture_capacity = <cf.UInt32>(max_frames * channels * sizeof(cf.Float32))
        self._capture_buffer = malloc(self._capture_capacity)
        if self._capture_buffer == NULL:
            raise MemoryError("Could not allocate capture buffer")

        status = at.AudioUnitInitialize(self.input_unit)
        if status != 0:
            raise RuntimeError(f"Could not initialize input unit: {status}")
        self._initialized = True

    def setup_direct(self, AudioRingBuffer ring not None, long input_device_id,
                     double sample_rate=44100.0, int channels=2, int max_frames=8192):
        """Push captured audio straight into a ring buffer via a nogil callback.

        Used for zero-GIL capture (a drain thread reads the ring) and loopback
        (the output render thread reads the same ring). No Python runs on the
        capture thread.
        """
        cdef cf.OSStatus status
        cdef at.AURenderCallbackStruct cb

        if channels < 1:
            raise ValueError("channels must be >= 1")
        if input_device_id <= 0:
            raise ValueError("a valid input device id is required")

        self._sample_rate = sample_rate
        self._channels = channels
        self._error = False

        self._configure_input_unit(input_device_id, sample_rate, channels)

        self._ctl = <InputControl*>malloc(sizeof(InputControl))
        if self._ctl == NULL:
            raise MemoryError("Could not allocate InputControl")
        memset(self._ctl, 0, sizeof(InputControl))
        self._ctl.unit = self.input_unit
        self._ctl.ring = ring.ptr()
        self._ctl.channels = <cf.UInt32>channels
        self._ctl.scratch_bytes = <cf.UInt32>(max_frames * channels * sizeof(cf.Float32))
        self._ctl.scratch = malloc(self._ctl.scratch_bytes)
        if self._ctl.scratch == NULL:
            raise MemoryError("Could not allocate capture scratch buffer")
        self._ring_obj = ring  # keep the ring alive while this unit runs

        cb.inputProc = ring_input_callback
        cb.inputProcRefCon = <void*>self._ctl
        status = at.AudioUnitSetProperty(
            self.input_unit, at.kAudioOutputUnitProperty_SetInputCallback,
            at.kAudioUnitScope_Global, 0, &cb, sizeof(cb))
        if status != 0:
            raise RuntimeError(f"Could not set input callback: {status}")

        status = at.AudioUnitInitialize(self.input_unit)
        if status != 0:
            raise RuntimeError(f"Could not initialize input unit: {status}")
        self._initialized = True

    def start(self):
        """Start capturing audio."""
        cdef cf.OSStatus status
        if not self._initialized:
            raise RuntimeError("Input stream not set up")
        status = at.AudioOutputUnitStart(self.input_unit)
        if status != 0:
            raise RuntimeError(f"Could not start input stream: {status}")
        self._active = True

    def stop(self):
        """Stop capturing audio."""
        cdef at.AudioUnit u
        if not self._initialized or not self._active:
            return
        # Release the GIL: AudioOutputUnitStop waits for the in-flight capture
        # callback to return, and that callback (input_stream_capture_callback)
        # blocks on `with gil:`. Holding the GIL here would deadlock it.
        u = self.input_unit
        with nogil:
            at.AudioOutputUnitStop(u)
        self._active = False

    def close(self):
        """Stop and dispose the input unit."""
        cdef at.AudioUnit u
        if self.input_unit != NULL:
            # Release the GIL for the same reason as stop(): stop/uninitialize/
            # dispose each wait for any running capture callback to finish, and
            # that callback needs the GIL. Null the handle first so no other
            # path re-enters teardown on the same unit.
            u = self.input_unit
            self.input_unit = NULL
            self._active = False
            with nogil:
                at.AudioOutputUnitStop(u)
                at.AudioUnitUninitialize(u)
                at.AudioComponentInstanceDispose(u)
        if self._capture_buffer != NULL:
            free(self._capture_buffer)
            self._capture_buffer = NULL
        # The unit is stopped and disposed, so no callback can touch _ctl.
        if self._ctl != NULL:
            if self._ctl.scratch != NULL:
                free(self._ctl.scratch)
            free(self._ctl)
            self._ctl = NULL
        self._initialized = False
        self._callback = None
        self._ring_obj = None

    @property
    def is_active(self):
        return bool(self._active)

    @property
    def had_error(self):
        return bool(self._error)

    @property
    def last_status(self):
        # In direct (ring) mode the capture error is recorded on the control block.
        if self._ctl != NULL:
            return int(_at_load_i32(&self._ctl.last_status))
        return self._last_status

    def __dealloc__(self):
        cdef at.AudioUnit u
        if self.input_unit != NULL:
            u = self.input_unit
            self.input_unit = NULL
            with nogil:
                at.AudioOutputUnitStop(u)
                at.AudioUnitUninitialize(u)
                at.AudioComponentInstanceDispose(u)
        if self._capture_buffer != NULL:
            free(self._capture_buffer)
            self._capture_buffer = NULL
        if self._ctl != NULL:
            if self._ctl.scratch != NULL:
                free(self._ctl.scratch)
            free(self._ctl)
            self._ctl = NULL


cdef class AudioRecorder:
    """Pure Cython audio recorder using AudioQueue for input capture

    Records audio from the default input device to a buffer that can be
    saved to a file.
    """
    cdef AudioRecorderData recorder_data
    cdef at.AudioQueueRef audio_queue
    cdef at.AudioQueueBufferRef buffers[NUM_RECORD_BUFFERS]
    cdef at.AudioStreamBasicDescription format
    cdef bint initialized
    cdef str output_path

    def __init__(self, sample_rate=44100, channels=2):
        """Initialize the AudioRecorder

        Args:
            sample_rate: Sample rate for recording (default: 44100)
            channels: Number of channels (1=mono, 2=stereo, default: 2)
        """
        memset(&self.recorder_data, 0, sizeof(AudioRecorderData))
        self.audio_queue = NULL
        self.initialized = False
        self.output_path = None

        # Store format parameters
        self.recorder_data.sample_rate = sample_rate
        self.recorder_data.channels = channels

        # Initialize format
        self.format.mSampleRate = sample_rate
        self.format.mFormatID = ca.kAudioFormatLinearPCM
        self.format.mFormatFlags = ca.kLinearPCMFormatFlagIsFloat
        self.format.mBytesPerPacket = sizeof(cf.Float32) * channels
        self.format.mFramesPerPacket = 1
        self.format.mBytesPerFrame = sizeof(cf.Float32) * channels
        self.format.mChannelsPerFrame = channels
        self.format.mBitsPerChannel = 32
        self.format.mReserved = 0

    def setup_input(self, float duration):
        """Setup the audio input queue for recording

        Args:
            duration: Maximum recording duration in seconds
        """
        cdef cf.OSStatus status
        cdef cf.UInt32 buffer_size
        cdef int i

        # A repeat setup replaces the queue; the old one still points at
        # recorder_data and would keep writing into the new buffer.
        if self.audio_queue != NULL:
            at.AudioQueueStop(self.audio_queue, True)
            at.AudioQueueDispose(self.audio_queue, True)
            self.audio_queue = NULL
            self.initialized = False
        if self.recorder_data.buffer != NULL:
            free(self.recorder_data.buffer)
            self.recorder_data.buffer = NULL

        # Calculate buffer sizes
        self.recorder_data.buffer_size_frames = <cf.UInt32>(duration * self.recorder_data.sample_rate)
        _at_store_u64(&self.recorder_data.state, 0)

        # Allocate main recording buffer
        cdef size_t total_bytes = <size_t>(self.recorder_data.buffer_size_frames * self.recorder_data.channels * sizeof(cf.Float32))
        self.recorder_data.buffer = <cf.Float32*>malloc(total_bytes)
        if self.recorder_data.buffer == NULL:
            raise MemoryError("Could not allocate recording buffer")
        memset(self.recorder_data.buffer, 0, total_bytes)

        # Create audio queue for input
        # IMPORTANT: Use current thread's run loop so callbacks work when we call run_loop()
        status = at.AudioQueueNewInput(
            &self.format,
            audio_recorder_input_callback,
            &self.recorder_data,
            cf.CFRunLoopGetCurrent(),  # Use THIS thread's run loop
            cf.kCFRunLoopCommonModes,  # Use common modes for reliable scheduling
            0,     # Reserved flags
            &self.audio_queue
        )
        if status != 0:
            free(self.recorder_data.buffer)
            self.recorder_data.buffer = NULL
            raise RuntimeError(f"Could not create audio input queue: {status}")

        # Allocate and enqueue buffers
        buffer_size = <cf.UInt32>(RECORD_BUFFER_DURATION_SECONDS * self.recorder_data.sample_rate *
                                   self.recorder_data.channels * sizeof(cf.Float32))

        for i in range(NUM_RECORD_BUFFERS):
            status = at.AudioQueueAllocateBuffer(self.audio_queue, buffer_size, &self.buffers[i])
            if status != 0:
                at.AudioQueueDispose(self.audio_queue, True)
                self.audio_queue = NULL
                free(self.recorder_data.buffer)
                self.recorder_data.buffer = NULL
                raise RuntimeError(f"Could not allocate audio buffer {i}: {status}")

            status = at.AudioQueueEnqueueBuffer(self.audio_queue, self.buffers[i], 0, NULL)
            if status != 0:
                at.AudioQueueDispose(self.audio_queue, True)
                self.audio_queue = NULL
                free(self.recorder_data.buffer)
                self.recorder_data.buffer = NULL
                raise RuntimeError(f"Could not enqueue audio buffer {i}: {status}")

        self.initialized = True
        return 0  # noErr

    def start(self):
        """Start audio recording"""
        if not self.initialized:
            raise RuntimeError("AudioRecorder not initialized. Call setup_input() first.")

        _at_store_u64(&self.recorder_data.state, STATE_ACTIVE)

        cdef cf.OSStatus status = at.AudioQueueStart(self.audio_queue, NULL)
        if status != 0:
            _at_and_u64(&self.recorder_data.state, ~STATE_ACTIVE)
            raise RuntimeError(f"Could not start audio queue: {status}")

        return 0  # noErr

    def stop(self):
        """Stop audio recording"""
        if not self.initialized:
            return 0  # noErr

        _at_and_u64(&self.recorder_data.state, ~STATE_ACTIVE)

        cdef cf.OSStatus status = at.AudioQueueStop(self.audio_queue, True)
        if status != 0:
            raise RuntimeError(f"Could not stop audio queue: {status}")

        return 0  # noErr

    def is_recording(self):
        """Check if audio is currently being recorded"""
        return bool(_at_load_u64(&self.recorder_data.state) & STATE_ACTIVE)

    def get_progress(self):
        """Get current recording progress as a float (0.0 to 1.0)"""
        if self.recorder_data.buffer_size_frames == 0:
            return 0.0
        return <float>_recorded_frames(&self.recorder_data) / <float>self.recorder_data.buffer_size_frames

    def get_recorded_frames(self):
        """Get the number of frames recorded so far"""
        return _recorded_frames(&self.recorder_data)

    def get_recorded_duration(self):
        """Get the recorded duration in seconds"""
        if self.recorder_data.sample_rate == 0:
            return 0.0
        return <float>_recorded_frames(&self.recorder_data) / <float>self.recorder_data.sample_rate

    def run_loop(self, double seconds=0.1):
        """Run the CFRunLoop to process audio queue callbacks.

        Must be called periodically while recording to receive audio data.

        Args:
            seconds: How long to run the loop (default 0.1 seconds)
        """
        cf.CFRunLoopRunInMode(cf.kCFRunLoopDefaultMode, seconds, False)

    def save_to_file(self, str file_path):
        """Save the recorded audio to a WAV file

        Args:
            file_path: Path to save the WAV file
        """
        cdef bytes path_bytes = file_path.encode('utf-8')
        cdef cf.CFURLRef url_ref
        cdef at.ExtAudioFileRef ext_audio_file
        cdef cf.OSStatus status
        cdef cf.UInt32 num_frames
        cdef at.AudioStreamBasicDescription file_format
        cdef ca.AudioBufferList buffer_list

        num_frames = _recorded_frames(&self.recorder_data)
        if self.recorder_data.buffer == NULL or num_frames == 0:
            raise RuntimeError("No audio data to save")

        # Create file URL
        url_ref = cf.CFURLCreateFromFileSystemRepresentation(
            cf.kCFAllocatorDefault,
            <const cf.UInt8*>path_bytes,
            len(path_bytes),
            False
        )
        if url_ref == NULL:
            raise ValueError(f"Could not create URL for file: {file_path}")

        # Define file format (16-bit integer PCM for WAV compatibility)
        file_format.mSampleRate = self.recorder_data.sample_rate
        file_format.mFormatID = ca.kAudioFormatLinearPCM
        file_format.mFormatFlags = ca.kLinearPCMFormatFlagIsSignedInteger | ca.kLinearPCMFormatFlagIsPacked
        file_format.mBytesPerPacket = 2 * self.recorder_data.channels  # 16-bit = 2 bytes
        file_format.mFramesPerPacket = 1
        file_format.mBytesPerFrame = 2 * self.recorder_data.channels
        file_format.mChannelsPerFrame = self.recorder_data.channels
        file_format.mBitsPerChannel = 16
        file_format.mReserved = 0

        # Create ExtAudioFile (handles format conversion)
        status = at.ExtAudioFileCreateWithURL(
            url_ref,
            at.kAudioFileWAVEType,
            &file_format,
            NULL,  # No channel layout
            at.kAudioFileFlags_EraseFile,
            &ext_audio_file
        )
        cf.CFRelease(url_ref)

        if status != 0:
            raise RuntimeError(f"Could not create audio file: {status}")

        # Set client format (float32, what we have in memory)
        status = at.ExtAudioFileSetProperty(
            ext_audio_file,
            at.kExtAudioFileProperty_ClientDataFormat,
            sizeof(self.format),
            &self.format
        )
        if status != 0:
            at.ExtAudioFileDispose(ext_audio_file)
            raise RuntimeError(f"Could not set client format: {status}")

        # Prepare buffer list for writing
        buffer_list.mNumberBuffers = 1
        buffer_list.mBuffers[0].mNumberChannels = self.recorder_data.channels
        buffer_list.mBuffers[0].mDataByteSize = num_frames * self.recorder_data.channels * sizeof(cf.Float32)
        buffer_list.mBuffers[0].mData = self.recorder_data.buffer

        # Write audio data (ExtAudioFile converts float32 to int16)
        status = at.ExtAudioFileWrite(ext_audio_file, num_frames, &buffer_list)

        at.ExtAudioFileDispose(ext_audio_file)

        if status != 0:
            raise RuntimeError(f"Could not write audio data: {status}")

        return 0  # noErr

    def get_audio_data(self):
        """Get the recorded audio data as a Python bytes object

        Returns:
            bytes: Raw audio data (interleaved float32 samples)
        """
        cdef cf.UInt32 frames = _recorded_frames(&self.recorder_data)
        if self.recorder_data.buffer == NULL or frames == 0:
            return b''

        cdef size_t num_bytes = <size_t>frames * self.recorder_data.channels * sizeof(cf.Float32)
        # Use PyBytes_FromStringAndSize to avoid null-termination issues with binary data
        return (<char*>self.recorder_data.buffer)[:num_bytes]

    @property
    def sample_rate(self):
        """Get the sample rate"""
        return self.recorder_data.sample_rate

    @property
    def channels(self):
        """Get the number of channels"""
        return self.recorder_data.channels

    def has_audio_content(self):
        """Check if the recording contains actual audio (non-silent).

        Returns True if non-zero samples were detected, False if silent.
        Silent recordings typically indicate microphone permission issues.
        """
        cdef cf.UInt32 frames = _recorded_frames(&self.recorder_data)
        if self.recorder_data.buffer == NULL or frames == 0:
            return False

        cdef cf.UInt32 total_samples = frames * self.recorder_data.channels
        cdef cf.UInt32 i
        cdef cf.Float32 sample

        # Check a subset of samples for efficiency (every 100th sample)
        for i in range(0, total_samples, 100):
            sample = self.recorder_data.buffer[i]
            if sample != 0.0:
                return True

        return False

    def __dealloc__(self):
        """Clean up resources when the object is destroyed"""
        if self.audio_queue != NULL:
            at.AudioQueueStop(self.audio_queue, True)
            at.AudioQueueDispose(self.audio_queue, True)
            self.audio_queue = NULL

        if self.recorder_data.buffer != NULL:
            free(self.recorder_data.buffer)
            self.recorder_data.buffer = NULL


# AudioFileStream constant getter functions
def get_audio_file_stream_property_ready_to_produce_packets():
    """Get the ready to produce packets for an audio file stream"""
    return at.kAudioFileStreamProperty_ReadyToProducePackets

def get_audio_file_stream_property_file_format():
    """Get the file format for an audio file stream"""
    return at.kAudioFileStreamProperty_FileFormat

def get_audio_file_stream_property_data_format():
    """Get the data format for an audio file stream"""
    return at.kAudioFileStreamProperty_DataFormat

def get_audio_file_stream_property_format_list():
    """Get the format list for an audio file stream"""
    return at.kAudioFileStreamProperty_FormatList

def get_audio_file_stream_property_magic_cookie_data():
    """Get the magic cookie data for an audio file stream"""
    return at.kAudioFileStreamProperty_MagicCookieData

def get_audio_file_stream_property_audio_data_byte_count():
    """Get the audio data byte count for an audio file stream"""
    return at.kAudioFileStreamProperty_AudioDataByteCount

def get_audio_file_stream_property_audio_data_packet_count():
    """Get the audio data packet count for an audio file stream"""
    return at.kAudioFileStreamProperty_AudioDataPacketCount

def get_audio_file_stream_property_maximum_packet_size():
    """Get the maximum packet size for an audio file stream"""
    return at.kAudioFileStreamProperty_MaximumPacketSize

def get_audio_file_stream_property_data_offset():
    """Get the data offset for an audio file stream"""
    return at.kAudioFileStreamProperty_DataOffset

def get_audio_file_stream_property_channel_layout():
    """Get the channel layout for an audio file stream"""
    return at.kAudioFileStreamProperty_ChannelLayout

def get_audio_file_stream_property_packet_to_frame():
    """Get the packet to frame for an audio file stream"""
    return at.kAudioFileStreamProperty_PacketToFrame

def get_audio_file_stream_property_frame_to_packet():
    """Get the frame to packet for an audio file stream"""
    return at.kAudioFileStreamProperty_FrameToPacket

def get_audio_file_stream_property_packet_to_byte():
    """Get the packet to byte for an audio file stream"""
    return at.kAudioFileStreamProperty_PacketToByte

def get_audio_file_stream_property_byte_to_packet():
    """Get the byte to packet for an audio file stream"""
    return at.kAudioFileStreamProperty_ByteToPacket

def get_audio_file_stream_property_packet_table_info():
    """Get the packet table info for an audio file stream"""
    return at.kAudioFileStreamProperty_PacketTableInfo

def get_audio_file_stream_property_packet_size_upper_bound():
    """Get the packet size upper bound for an audio file stream"""
    return at.kAudioFileStreamProperty_PacketSizeUpperBound

def get_audio_file_stream_property_average_bytes_per_packet():
    """Get the average bytes per packet for an audio file stream"""
    return at.kAudioFileStreamProperty_AverageBytesPerPacket

def get_audio_file_stream_property_bit_rate():
    """Get the bit rate for an audio file stream"""
    return at.kAudioFileStreamProperty_BitRate

def get_audio_file_stream_property_info_dictionary():
    """Get the info dictionary for an audio file stream"""
    return at.kAudioFileStreamProperty_InfoDictionary

# AudioFileStream flag getter functions
def get_audio_file_stream_property_flag_property_is_cached():
    """Get the property is cached flag for an audio file stream"""
    return at.kAudioFileStreamPropertyFlag_PropertyIsCached

def get_audio_file_stream_property_flag_cache_property():
    """Get the cache property flag for an audio file stream"""
    return at.kAudioFileStreamPropertyFlag_CacheProperty

def get_audio_file_stream_parse_flag_discontinuity():
    """Get the discontinuity flag for an audio file stream"""
    return at.kAudioFileStreamParseFlag_Discontinuity

def get_audio_file_stream_seek_flag_offset_is_estimated():
    """Get the offset is estimated flag for an audio file stream"""
    return at.kAudioFileStreamSeekFlag_OffsetIsEstimated

# AudioFileStream error code getter functions
def get_audio_file_stream_error_unsupported_file_type():
    """Get the unsupported file type error for an audio file stream"""
    return at.kAudioFileStreamError_UnsupportedFileType

def get_audio_file_stream_error_unsupported_data_format():
    """Get the unsupported data format error for an audio file stream"""
    return at.kAudioFileStreamError_UnsupportedDataFormat

def get_audio_file_stream_error_unsupported_property():
    """Get the unsupported property error for an audio file stream"""
    return at.kAudioFileStreamError_UnsupportedProperty

def get_audio_file_stream_error_bad_property_size():
    """Get the bad property size error for an audio file stream"""
    return at.kAudioFileStreamError_BadPropertySize

def get_audio_file_stream_error_not_optimized():
    """Get the not optimized error for an audio file stream"""
    return at.kAudioFileStreamError_NotOptimized

def get_audio_file_stream_error_invalid_packet_offset():
    """Get the invalid packet offset error for an audio file stream"""
    return at.kAudioFileStreamError_InvalidPacketOffset

def get_audio_file_stream_error_invalid_file():
    """Get the invalid file error for an audio file stream"""
    return at.kAudioFileStreamError_InvalidFile

def get_audio_file_stream_error_value_unknown():
    """Get the value unknown error for an audio file stream"""
    return at.kAudioFileStreamError_ValueUnknown

def get_audio_file_stream_error_data_unavailable():
    """Get the data unavailable error for an audio file stream"""
    return at.kAudioFileStreamError_DataUnavailable

def get_audio_file_stream_error_illegal_operation():
    """Get the illegal operation error for an audio file stream"""
    return at.kAudioFileStreamError_IllegalOperation

def get_audio_file_stream_error_unspecified_error():
    """Get the unspecified error for an audio file stream"""
    return at.kAudioFileStreamError_UnspecifiedError

def get_audio_file_stream_error_discontinuity_cant_recover():
    """Get the discontinuity cant recover error for an audio file stream"""
    return at.kAudioFileStreamError_DiscontinuityCantRecover


# AudioServices Functions
def audio_services_create_system_sound_id(str file_path):
    """Create a SystemSoundID from an audio file path"""
    cdef at.SystemSoundID sound_id
    cdef cf.CFURLRef url_ref
    cdef bytes path_bytes = file_path.encode('utf-8')

    url_ref = cf.CFURLCreateFromFileSystemRepresentation(
        cf.kCFAllocatorDefault,
        <const cf.UInt8*>path_bytes,
        len(path_bytes),
        False
    )

    if not url_ref:
        raise ValueError("Could not create URL from file path")

    cdef cf.OSStatus status = at.AudioServicesCreateSystemSoundID(
        url_ref,
        &sound_id
    )

    cf.CFRelease(url_ref)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioServicesCreateSystemSoundID"))

    return <long>sound_id


def audio_services_dispose_system_sound_id(long sound_id):
    """Dispose a SystemSoundID"""
    cdef at.SystemSoundID system_sound_id = <at.SystemSoundID>sound_id
    cdef cf.OSStatus status = at.AudioServicesDisposeSystemSoundID(system_sound_id)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioServicesDisposeSystemSoundID"))

    return status


def audio_services_play_system_sound(long sound_id):
    """Play a system sound (deprecated but widely used)"""
    cdef at.SystemSoundID system_sound_id = <at.SystemSoundID>sound_id
    at.AudioServicesPlaySystemSound(system_sound_id)


def audio_services_play_alert_sound(long sound_id):
    """Play an alert sound (deprecated but widely used)"""
    cdef at.SystemSoundID system_sound_id = <at.SystemSoundID>sound_id
    at.AudioServicesPlayAlertSound(system_sound_id)


def audio_services_get_property(int property_id, long specifier_value=0):
    """Get an AudioServices property"""
    cdef at.AudioServicesPropertyID prop_id = <at.AudioServicesPropertyID>property_id
    cdef cf.UInt32 data_size = 0
    cdef cf.Boolean writable = False
    cdef cf.UInt32 specifier = <cf.UInt32>specifier_value

    # Get property info first
    cdef cf.OSStatus status = at.AudioServicesGetPropertyInfo(
        prop_id,
        sizeof(cf.UInt32) if specifier_value != 0 else 0,
        &specifier if specifier_value != 0 else NULL,
        &data_size,
        &writable
    )

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioServicesGetPropertyInfo"))

    # Allocate buffer and get property data
    cdef char* buffer = <char*>malloc(data_size)
    cdef cf.UInt32 actual_size = data_size
    if not buffer:
        raise MemoryError("Could not allocate memory for property data")

    try:
        status = at.AudioServicesGetProperty(
            prop_id,
            sizeof(cf.UInt32) if specifier_value != 0 else 0,
            &specifier if specifier_value != 0 else NULL,
            &actual_size,
            buffer
        )

        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "AudioServicesGetProperty"))

        # Return property value based on size
        if data_size == 4:
            return (<cf.UInt32*>buffer)[0]
        else:
            return buffer[:actual_size]

    finally:
        free(buffer)


def audio_services_set_property(int property_id, data, long specifier_value=0):
    """Set an AudioServices property"""
    cdef at.AudioServicesPropertyID prop_id = <at.AudioServicesPropertyID>property_id
    cdef cf.UInt32 specifier = <cf.UInt32>specifier_value
    cdef cf.UInt32 uint_data
    cdef bytes byte_data
    cdef const void* data_ptr
    cdef cf.UInt32 data_size

    # Handle different data types
    if isinstance(data, int):
        uint_data = <cf.UInt32>data
        data_ptr = <const void*>&uint_data
        data_size = sizeof(cf.UInt32)
    elif isinstance(data, bytes):
        byte_data = data
        data_ptr = <const void*>byte_data
        data_size = len(byte_data)
    else:
        raise TypeError("Data must be int or bytes")

    cdef cf.OSStatus status = at.AudioServicesSetProperty(
        prop_id,
        sizeof(cf.UInt32) if specifier_value != 0 else 0,
        &specifier if specifier_value != 0 else NULL,
        data_size,
        data_ptr
    )

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AudioServicesSetProperty"))

    return status


# AudioServices constant getter functions
def get_audio_services_no_error():
    """Get the no error for an audio services"""
    return at.kAudioServicesNoError

def get_audio_services_unsupported_property_error():
    """Get the unsupported property error for an audio services"""
    return at.kAudioServicesUnsupportedPropertyError

def get_audio_services_bad_property_size_error():
    """Get the bad property size error for an audio services"""
    return at.kAudioServicesBadPropertySizeError

def get_audio_services_bad_specifier_size_error():
    """Get the bad specifier size error for an audio services"""
    return at.kAudioServicesBadSpecifierSizeError

def get_audio_services_system_sound_unspecified_error():
    """Get the system sound unspecified error for an audio services"""
    return at.kAudioServicesSystemSoundUnspecifiedError

def get_audio_services_system_sound_client_timed_out_error():
    """Get the system sound client timed out error for an audio services"""
    return at.kAudioServicesSystemSoundClientTimedOutError

def get_audio_services_system_sound_exceeded_maximum_duration_error():
    """Get the system sound exceeded maximum duration error for an audio services"""
    return at.kAudioServicesSystemSoundExceededMaximumDurationError

def get_system_sound_id_user_preferred_alert():
    """Get the user preferred alert for an audio services"""
    return at.kSystemSoundID_UserPreferredAlert

def get_system_sound_id_flash_screen():
    """Get the flash screen for an audio services"""
    return at.kSystemSoundID_FlashScreen

def get_system_sound_id_vibrate():
    """Get the vibrate for an audio services"""
    return at.kSystemSoundID_Vibrate

def get_user_preferred_alert():
    """Get the user preferred alert for an audio services"""
    return at.kUserPreferredAlert

def get_audio_services_property_is_ui_sound():
    """Get the is ui sound for an audio services"""
    return at.kAudioServicesPropertyIsUISound

def get_audio_services_property_complete_playback_if_app_dies():
    """Get the complete playback if app dies for an audio services"""
    return at.kAudioServicesPropertyCompletePlaybackIfAppDies


def test_error() -> int:
    """Test function to verify the module works"""
    return ca.kAudio_UnimplementedError


# ===== MusicDevice API =====

def music_device_midi_event(long unit, int status, int data1, int data2, int offset_sample_frame=0):
    """Send a MIDI channel message to a music device audio unit.

    Args:
        unit: The MusicDeviceComponent (AudioComponentInstance)
        status: MIDI status byte (includes channel and command)
        data1: First MIDI data byte (0-127)
        data2: Second MIDI data byte (0-127), or 0 if not needed
        offset_sample_frame: Sample offset for scheduling (default 0)

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If the MIDI event fails
    """
    cdef cf.OSStatus status_result = at.MusicDeviceMIDIEvent(
        <at.MusicDeviceComponent>unit,
        <cf.UInt32>status,
        <cf.UInt32>data1,
        <cf.UInt32>data2,
        <cf.UInt32>offset_sample_frame)

    if status_result != 0:
        raise RuntimeError(f"MusicDeviceMIDIEvent failed with status: {status_result}")
    return status_result

def music_device_sysex(long unit, bytes data):
    """Send a System Exclusive MIDI message to a music device audio unit.

    Args:
        unit: The MusicDeviceComponent (AudioComponentInstance)
        data: Complete MIDI SysEx message including F0 and F7 bytes

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If the SysEx message fails
    """
    cdef const cf.UInt8* data_ptr = <const cf.UInt8*><char*>data
    cdef cf.UInt32 length = len(data)

    cdef cf.OSStatus status = at.MusicDeviceSysEx(
        <at.MusicDeviceComponent>unit,
        data_ptr,
        length)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MusicDeviceSysEx"))
    return status

def music_device_start_note(long unit, int instrument_id, int group_id, float pitch, float velocity, int offset_sample_frame=0, list controls=None):
    """Start a note on a music device audio unit.

    Args:
        unit: The MusicDeviceComponent (AudioComponentInstance)
        instrument_id: Instrument ID (use kMusicNoteEvent_Unused for current patch)
        group_id: Group/channel ID (0-based)
        pitch: MIDI pitch (0-127, can be fractional)
        velocity: MIDI velocity (0-127, can be fractional)
        offset_sample_frame: Sample offset for scheduling (default 0)
        controls: Optional list of (parameter_id, value) tuples for additional controls

    Returns:
        NoteInstanceID token for stopping the note

    Raises:
        RuntimeError: If starting the note fails
    """
    cdef at.NoteInstanceID note_instance_id
    cdef at.MusicDeviceNoteParams* params
    cdef cf.UInt32 arg_count = 2  # pitch + velocity
    cdef int num_controls = 0
    cdef cf.OSStatus status

    if controls:
        num_controls = len(controls)
        arg_count += num_controls

    # Allocate memory for note parameters
    # MusicDeviceNoteParams already includes mControls[1], so sizeof covers 0 or 1 controls.
    # Only allocate extra space when num_controls > 1 to avoid size_t underflow.
    cdef size_t params_size = sizeof(at.MusicDeviceNoteParams)
    if num_controls > 1:
        params_size += (num_controls - 1) * sizeof(at.NoteParamsControlValue)
    params = <at.MusicDeviceNoteParams*>malloc(params_size)
    if not params:
        raise MemoryError("Could not allocate memory for note parameters")

    try:
        params.argCount = arg_count
        params.mPitch = pitch
        params.mVelocity = velocity

        # Add control parameters if provided
        if controls:
            for i, (param_id, value) in enumerate(controls):
                params.mControls[i].mID = <at.AudioUnitParameterID>param_id
                params.mControls[i].mValue = <at.AudioUnitParameterValue>value

        status = at.MusicDeviceStartNote(
            <at.MusicDeviceComponent>unit,
            <at.MusicDeviceInstrumentID>instrument_id,
            <at.MusicDeviceGroupID>group_id,
            &note_instance_id,
            <cf.UInt32>offset_sample_frame,
            params)

        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "MusicDeviceStartNote"))

        return <long>note_instance_id

    finally:
        free(params)

def music_device_stop_note(long unit, int group_id, long note_instance_id, int offset_sample_frame=0):
    """Stop a note that was started with music_device_start_note.

    Args:
        unit: The MusicDeviceComponent (AudioComponentInstance)
        group_id: Group/channel ID that the note was started on
        note_instance_id: Token returned by music_device_start_note
        offset_sample_frame: Sample offset for scheduling (default 0)

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If stopping the note fails
    """
    cdef cf.OSStatus status = at.MusicDeviceStopNote(
        <at.MusicDeviceComponent>unit,
        <at.MusicDeviceGroupID>group_id,
        <at.NoteInstanceID>note_instance_id,
        <cf.UInt32>offset_sample_frame)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MusicDeviceStopNote"))
    return status

# Convenience functions for creating standard note parameters

def create_music_device_std_note_params(float pitch, float velocity):
    """Create standard note parameters with just pitch and velocity.

    Args:
        pitch: MIDI pitch (0-127, can be fractional)
        velocity: MIDI velocity (0-127, can be fractional)

    Returns:
        Dictionary with argCount, pitch, and velocity
    """
    return {
        'argCount': 2,
        'pitch': pitch,
        'velocity': velocity
    }

def create_music_device_note_params(float pitch, float velocity, list controls):
    """Create note parameters with pitch, velocity, and additional controls.

    Args:
        pitch: MIDI pitch (0-127, can be fractional)
        velocity: MIDI velocity (0-127, can be fractional)
        controls: List of (parameter_id, value) tuples

    Returns:
        Dictionary with all note parameters
    """
    return {
        'argCount': 2 + len(controls),
        'pitch': pitch,
        'velocity': velocity,
        'controls': controls
    }

# MusicDevice constants

def get_music_note_event_use_group_instrument():
    """Get the constant for using the current patch for a group."""
    return at.kMusicNoteEvent_UseGroupInstrument

def get_music_note_event_unused():
    """Get the constant for unused instrument ID."""
    return at.kMusicNoteEvent_Unused

def get_music_device_range():
    """Get the MusicDevice selector range start."""
    return at.kMusicDeviceRange

def get_music_device_midi_event_select():
    """Get the MusicDevice MIDI event selector."""
    return at.kMusicDeviceMIDIEventSelect

def get_music_device_sysex_select():
    """Get the MusicDevice SysEx selector."""
    return at.kMusicDeviceSysExSelect

def get_music_device_start_note_select():
    """Get the MusicDevice start note selector."""
    return at.kMusicDeviceStartNoteSelect

def get_music_device_stop_note_select():
    """Get the MusicDevice stop note selector."""
    return at.kMusicDeviceStopNoteSelect

def get_music_device_midi_event_list_select():
    """Get the MusicDevice MIDI event list selector."""
    return at.kMusicDeviceMIDIEventListSelect

# Helper functions for MIDI data

def midi_note_on(int channel, int note, int velocity):
    """Create a MIDI Note On status byte.

    Args:
        channel: MIDI channel (0-15)
        note: MIDI note number (0-127)
        velocity: MIDI velocity (0-127)

    Returns:
        Tuple of (status, data1, data2)
    """
    status = 0x90 | (channel & 0x0F)  # Note On + channel
    return (status, note & 0x7F, velocity & 0x7F)

def midi_note_off(int channel, int note, int velocity=0):
    """Create a MIDI Note Off status byte.

    Args:
        channel: MIDI channel (0-15)
        note: MIDI note number (0-127)
        velocity: MIDI velocity (0-127, default 0)

    Returns:
        Tuple of (status, data1, data2)
    """
    status = 0x80 | (channel & 0x0F)  # Note Off + channel
    return (status, note & 0x7F, velocity & 0x7F)

def midi_control_change(int channel, int controller, int value):
    """Create a MIDI Control Change message.

    Args:
        channel: MIDI channel (0-15)
        controller: Controller number (0-127)
        value: Controller value (0-127)

    Returns:
        Tuple of (status, data1, data2)
    """
    status = 0xB0 | (channel & 0x0F)  # Control Change + channel
    return (status, controller & 0x7F, value & 0x7F)

def midi_program_change(int channel, int program):
    """Create a MIDI Program Change message.

    Args:
        channel: MIDI channel (0-15)
        program: Program number (0-127)

    Returns:
        Tuple of (status, data1, data2)
    """
    status = 0xC0 | (channel & 0x0F)  # Program Change + channel
    return (status, program & 0x7F, 0)

def midi_pitch_bend(int channel, int value):
    """Create a MIDI Pitch Bend message.

    Args:
        channel: MIDI channel (0-15)
        value: Pitch bend value (0-16383, 8192 = center)

    Returns:
        Tuple of (status, data1, data2)
    """
    status = 0xE0 | (channel & 0x0F)  # Pitch Bend + channel
    lsb = value & 0x7F
    msb = (value >> 7) & 0x7F
    return (status, lsb, msb)


# ===== MusicPlayer API =====

# MusicPlayer functions

def new_music_player():
    """Create a new music player.

    Returns:
        MusicPlayer handle

    Raises:
        RuntimeError: If player creation fails
    """
    cdef at.MusicPlayer player
    cdef cf.OSStatus status = at.NewMusicPlayer(&player)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "NewMusicPlayer"))
    return <long>player

def dispose_music_player(long player):
    """Dispose a music player.

    Args:
        player: The MusicPlayer handle to dispose

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If disposal fails
    """
    cdef cf.OSStatus status = at.DisposeMusicPlayer(<at.MusicPlayer>player)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "DisposeMusicPlayer"))
    return status

def music_player_set_sequence(long player, long sequence):
    """Set the sequence for the player to play.

    Args:
        player: The MusicPlayer handle
        sequence: The MusicSequence handle (or 0 for NULL)

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If setting sequence fails
    """
    cdef at.MusicSequence seq = <at.MusicSequence>sequence if sequence != 0 else NULL
    cdef cf.OSStatus status = at.MusicPlayerSetSequence(<at.MusicPlayer>player, seq)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MusicPlayerSetSequence"))
    return status

def music_player_get_sequence(long player):
    """Get the sequence attached to a player.

    Args:
        player: The MusicPlayer handle

    Returns:
        MusicSequence handle

    Raises:
        RuntimeError: If getting sequence fails
    """
    cdef at.MusicSequence sequence
    cdef cf.OSStatus status = at.MusicPlayerGetSequence(<at.MusicPlayer>player, &sequence)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MusicPlayerGetSequence"))
    return <long>sequence

def music_player_set_time(long player, double time):
    """Set the current time on the player.

    Args:
        player: The MusicPlayer handle
        time: The new time value in beats

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If setting time fails
    """
    cdef cf.OSStatus status = at.MusicPlayerSetTime(<at.MusicPlayer>player, <at.MusicTimeStamp>time)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MusicPlayerSetTime"))
    return status

def music_player_get_time(long player):
    """Get the current time of the player.

    Args:
        player: The MusicPlayer handle

    Returns:
        Current time value in beats

    Raises:
        RuntimeError: If getting time fails
    """
    cdef at.MusicTimeStamp time
    cdef cf.OSStatus status = at.MusicPlayerGetTime(<at.MusicPlayer>player, &time)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MusicPlayerGetTime"))
    return <double>time

def music_player_preroll(long player):
    """Prepare the player for playing.

    Args:
        player: The MusicPlayer handle

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If preroll fails
    """
    cdef cf.OSStatus status = at.MusicPlayerPreroll(<at.MusicPlayer>player)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MusicPlayerPreroll"))
    return status

def music_player_start(long player):
    """Start the player.

    Args:
        player: The MusicPlayer handle

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If start fails
    """
    cdef cf.OSStatus status = at.MusicPlayerStart(<at.MusicPlayer>player)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MusicPlayerStart"))
    return status

def music_player_stop(long player):
    """Stop the player.

    Args:
        player: The MusicPlayer handle

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If stop fails
    """
    cdef cf.OSStatus status = at.MusicPlayerStop(<at.MusicPlayer>player)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MusicPlayerStop"))
    return status

def music_player_is_playing(long player):
    """Check if the player is playing.

    Args:
        player: The MusicPlayer handle

    Returns:
        True if playing, False if not

    Raises:
        RuntimeError: If check fails
    """
    cdef cf.Boolean is_playing
    cdef cf.OSStatus status = at.MusicPlayerIsPlaying(<at.MusicPlayer>player, &is_playing)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MusicPlayerIsPlaying"))
    return bool(is_playing)

def music_player_set_play_rate_scalar(long player, double scale_rate):
    """Scale the playback rate of the player.

    Args:
        player: The MusicPlayer handle
        scale_rate: Playback rate scalar (e.g., 2.0 = double speed, 0.5 = half speed)

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If setting rate fails
    """
    if scale_rate <= 0:
        raise ValueError("Scale rate must be greater than zero")

    cdef cf.OSStatus status = at.MusicPlayerSetPlayRateScalar(<at.MusicPlayer>player, <ca.Float64>scale_rate)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MusicPlayerSetPlayRateScalar"))
    return status

def music_player_get_play_rate_scalar(long player):
    """Get the playback rate scalar of the player.

    Args:
        player: The MusicPlayer handle

    Returns:
        Current playback rate scalar

    Raises:
        RuntimeError: If getting rate fails
    """
    cdef ca.Float64 scale_rate
    cdef cf.OSStatus status = at.MusicPlayerGetPlayRateScalar(<at.MusicPlayer>player, &scale_rate)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MusicPlayerGetPlayRateScalar"))
    return <double>scale_rate

# MusicSequence functions

def new_music_sequence():
    """Create a new empty music sequence.

    Returns:
        MusicSequence handle

    Raises:
        RuntimeError: If sequence creation fails
    """
    cdef at.MusicSequence sequence
    cdef cf.OSStatus status = at.NewMusicSequence(&sequence)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "NewMusicSequence"))
    return <long>sequence

def dispose_music_sequence(long sequence):
    """Dispose a music sequence.

    Args:
        sequence: The MusicSequence handle to dispose

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If disposal fails
    """
    cdef cf.OSStatus status = at.DisposeMusicSequence(<at.MusicSequence>sequence)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "DisposeMusicSequence"))
    return status

def music_sequence_new_track(long sequence):
    """Add a new track to the sequence.

    Args:
        sequence: The MusicSequence handle

    Returns:
        MusicTrack handle

    Raises:
        RuntimeError: If track creation fails
    """
    cdef at.MusicTrack track
    cdef cf.OSStatus status = at.MusicSequenceNewTrack(<at.MusicSequence>sequence, &track)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MusicSequenceNewTrack"))
    return <long>track

def music_sequence_dispose_track(long sequence, long track):
    """Remove and dispose a track from a sequence.

    Args:
        sequence: The MusicSequence handle
        track: The MusicTrack handle to remove

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If track disposal fails
    """
    cdef cf.OSStatus status = at.MusicSequenceDisposeTrack(<at.MusicSequence>sequence, <at.MusicTrack>track)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MusicSequenceDisposeTrack"))
    return status

def music_sequence_get_track_count(long sequence):
    """Get the number of tracks in a sequence.

    Args:
        sequence: The MusicSequence handle

    Returns:
        Number of tracks

    Raises:
        RuntimeError: If getting track count fails
    """
    cdef cf.UInt32 track_count
    cdef cf.OSStatus status = at.MusicSequenceGetTrackCount(<at.MusicSequence>sequence, &track_count)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MusicSequenceGetTrackCount"))
    return track_count

def music_sequence_get_ind_track(long sequence, int track_index):
    """Get a track at the specified index.

    Args:
        sequence: The MusicSequence handle
        track_index: Zero-based track index

    Returns:
        MusicTrack handle

    Raises:
        RuntimeError: If getting track fails
    """
    cdef at.MusicTrack track
    cdef cf.OSStatus status = at.MusicSequenceGetIndTrack(<at.MusicSequence>sequence, <cf.UInt32>track_index, &track)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MusicSequenceGetIndTrack"))
    return <long>track

def music_sequence_get_tempo_track(long sequence):
    """Get the tempo track of the sequence.

    Args:
        sequence: The MusicSequence handle

    Returns:
        MusicTrack handle for the tempo track

    Raises:
        RuntimeError: If getting tempo track fails
    """
    cdef at.MusicTrack track
    cdef cf.OSStatus status = at.MusicSequenceGetTempoTrack(<at.MusicSequence>sequence, &track)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MusicSequenceGetTempoTrack"))
    return <long>track

def music_sequence_set_sequence_type(long sequence, int sequence_type):
    """Set the sequence type.

    Args:
        sequence: The MusicSequence handle
        sequence_type: The sequence type (beats, seconds, or samples)

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If setting sequence type fails
    """
    cdef cf.OSStatus status = at.MusicSequenceSetSequenceType(<at.MusicSequence>sequence, <cf.UInt32>sequence_type)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MusicSequenceSetSequenceType"))
    return status

def music_sequence_get_sequence_type(long sequence):
    """Get the sequence type.

    Args:
        sequence: The MusicSequence handle

    Returns:
        Sequence type constant

    Raises:
        RuntimeError: If getting sequence type fails
    """
    cdef cf.UInt32 sequence_type
    cdef cf.OSStatus status = at.MusicSequenceGetSequenceType(<at.MusicSequence>sequence, &sequence_type)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MusicSequenceGetSequenceType"))
    return sequence_type

def music_sequence_file_load(long sequence, str file_path, int file_type_hint=0, int flags=0):
    """Load a file into the sequence.

    Args:
        sequence: The MusicSequence handle
        file_path: Path to the file to load
        file_type_hint: File type hint (default 0 for auto-detect)
        flags: Load flags (default 0)

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If file loading fails
    """
    cdef bytes path_bytes = file_path.encode('utf-8')
    cdef cf.CFURLRef url_ref = cf.CFURLCreateFromFileSystemRepresentation(
        cf.kCFAllocatorDefault,
        <const cf.UInt8*>path_bytes,
        len(path_bytes),
        False
    )
    cdef cf.OSStatus status

    if not url_ref:
        raise ValueError(f"Could not create URL from file path: {file_path}")

    try:
        status = at.MusicSequenceFileLoad(
            <at.MusicSequence>sequence,
            url_ref,
            <cf.UInt32>file_type_hint,
            <cf.UInt32>flags
        )

        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "MusicSequenceFileLoad"))
        return status

    finally:
        cf.CFRelease(url_ref)

# MusicTrack functions

def music_track_new_midi_note_event(long track, double timestamp, int channel, int note, int velocity, int release_velocity, double duration):
    """Add a MIDI note event to a track.

    Args:
        track: The MusicTrack handle
        timestamp: The time stamp in beats
        channel: MIDI channel (0-15)
        note: MIDI note number (0-127)
        velocity: Note on velocity (0-127)
        release_velocity: Note off velocity (0-127)
        duration: Note duration in beats

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If adding event fails
    """
    cdef at.MIDINoteMessage message
    message.channel = <cf.UInt8>(channel & 0x0F)
    message.note = <cf.UInt8>(note & 0x7F)
    message.velocity = <cf.UInt8>(velocity & 0x7F)
    message.releaseVelocity = <cf.UInt8>(release_velocity & 0x7F)
    message.duration = <ca.Float32>duration

    cdef cf.OSStatus status = at.MusicTrackNewMIDINoteEvent(
        <at.MusicTrack>track,
        <at.MusicTimeStamp>timestamp,
        &message
    )

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MusicTrackNewMIDINoteEvent"))
    return status

def music_track_new_midi_channel_event(long track, double timestamp, int status, int data1, int data2):
    """Add a MIDI channel event to a track.

    Args:
        track: The MusicTrack handle
        timestamp: The time stamp in beats
        status: MIDI status byte
        data1: First data byte
        data2: Second data byte

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If adding event fails
    """
    cdef at.MIDIChannelMessage message
    message.status = <cf.UInt8>status
    message.data1 = <cf.UInt8>data1
    message.data2 = <cf.UInt8>data2
    message.reserved = 0

    cdef cf.OSStatus status_result = at.MusicTrackNewMIDIChannelEvent(
        <at.MusicTrack>track,
        <at.MusicTimeStamp>timestamp,
        &message
    )

    if status_result != 0:
        raise RuntimeError(f"MusicTrackNewMIDIChannelEvent failed with status: {status_result}")
    return status_result

def music_track_new_extended_tempo_event(long track, double timestamp, double bpm):
    """Add a tempo event to a track.

    Args:
        track: The MusicTrack handle
        timestamp: The time stamp in beats
        bpm: Beats per minute

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If adding event fails
    """
    if bpm <= 0:
        raise ValueError("BPM must be greater than zero")

    cdef cf.OSStatus status = at.MusicTrackNewExtendedTempoEvent(
        <at.MusicTrack>track,
        <at.MusicTimeStamp>timestamp,
        <ca.Float64>bpm
    )

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MusicTrackNewExtendedTempoEvent"))
    return status

# MusicPlayer constants

def get_music_event_type_null():
    """Get the NULL event type constant."""
    return at.kMusicEventType_NULL

def get_music_event_type_extended_note():
    """Get the extended note event type constant."""
    return at.kMusicEventType_ExtendedNote

def get_music_event_type_extended_tempo():
    """Get the extended tempo event type constant."""
    return at.kMusicEventType_ExtendedTempo

def get_music_event_type_user():
    """Get the user event type constant."""
    return at.kMusicEventType_User

def get_music_event_type_meta():
    """Get the meta event type constant."""
    return at.kMusicEventType_Meta

def get_music_event_type_midi_note_message():
    """Get the MIDI note message event type constant."""
    return at.kMusicEventType_MIDINoteMessage

def get_music_event_type_midi_channel_message():
    """Get the MIDI channel message event type constant."""
    return at.kMusicEventType_MIDIChannelMessage

def get_music_event_type_midi_raw_data():
    """Get the MIDI raw data event type constant."""
    return at.kMusicEventType_MIDIRawData

def get_music_event_type_parameter():
    """Get the parameter event type constant."""
    return at.kMusicEventType_Parameter

def get_music_event_type_au_preset():
    """Get the AU preset event type constant."""
    return at.kMusicEventType_AUPreset

def get_music_sequence_type_beats():
    """Get the beats sequence type constant."""
    return at.kMusicSequenceType_Beats

def get_music_sequence_type_seconds():
    """Get the seconds sequence type constant."""
    return at.kMusicSequenceType_Seconds

def get_music_sequence_type_samples():
    """Get the samples sequence type constant."""
    return at.kMusicSequenceType_Samples

def get_music_sequence_file_any_type():
    """Get the any file type constant."""
    return at.kMusicSequenceFile_AnyType

def get_music_sequence_file_midi_type():
    """Get the MIDI file type constant."""
    return at.kMusicSequenceFile_MIDIType

def get_music_sequence_file_imelody_type():
    """Get the iMelody file type constant."""
    return at.kMusicSequenceFile_iMelodyType

def get_sequence_track_property_loop_info():
    """Get the loop info track property constant."""
    return at.kSequenceTrackProperty_LoopInfo

def get_sequence_track_property_offset_time():
    """Get the offset time track property constant."""
    return at.kSequenceTrackProperty_OffsetTime

def get_sequence_track_property_mute_status():
    """Get the mute status track property constant."""
    return at.kSequenceTrackProperty_MuteStatus

def get_sequence_track_property_solo_status():
    """Get the solo status track property constant."""
    return at.kSequenceTrackProperty_SoloStatus

def get_sequence_track_property_automated_parameters():
    """Get the automated parameters track property constant."""
    return at.kSequenceTrackProperty_AutomatedParameters

def get_sequence_track_property_track_length():
    """Get the track length property constant."""
    return at.kSequenceTrackProperty_TrackLength

def get_sequence_track_property_time_resolution():
    """Get the time resolution property constant."""
    return at.kSequenceTrackProperty_TimeResolution

# Helper functions

def create_midi_note_message(int channel, int note, int velocity, int release_velocity=0, double duration=1.0):
    """Create a MIDI note message dictionary.

    Args:
        channel: MIDI channel (0-15)
        note: MIDI note number (0-127)
        velocity: Note on velocity (0-127)
        release_velocity: Note off velocity (0-127, default 0)
        duration: Note duration in beats (default 1.0)

    Returns:
        Dictionary with note message parameters
    """
    return {
        'channel': channel & 0x0F,
        'note': note & 0x7F,
        'velocity': velocity & 0x7F,
        'release_velocity': release_velocity & 0x7F,
        'duration': duration
    }

def create_midi_channel_message(int status, int data1, int data2=0):
    """Create a MIDI channel message dictionary.

    Args:
        status: MIDI status byte
        data1: First data byte
        data2: Second data byte (default 0)

    Returns:
        Dictionary with channel message parameters
    """
    return {
        'status': status & 0xFF,
        'data1': data1 & 0x7F,
        'data2': data2 & 0x7F
    }


# ===== CoreMIDI API =====

# ---------------------------------------------------------------------------
# MIDI input receive plumbing
#
# CoreMIDI delivers incoming packets by calling a C read proc on its own
# high-priority receive thread. Passing NULL for that proc is not legal: the
# framework dereferences it as soon as the first packet arrives, which crashes
# the process. Every input port and virtual destination therefore installs
# _midi_read_proc below, which either hands packets to a Python callback or
# buffers them for midi_input_poll().
# ---------------------------------------------------------------------------

import threading as _threading
from collections import deque as _deque


cdef extern from "mach/mach_time.h":
    ctypedef struct mach_timebase_info_data_t:
        cf.UInt32 numer
        cf.UInt32 denom
    int mach_timebase_info(mach_timebase_info_data_t* info) nogil
    cf.UInt64 mach_absolute_time() nogil


cdef double _midi_host_tick_seconds = 0.0


cdef _midi_init_host_timebase():
    global _midi_host_tick_seconds
    cdef mach_timebase_info_data_t info
    if mach_timebase_info(&info) == 0 and info.denom != 0:
        _midi_host_tick_seconds = (<double>info.numer / <double>info.denom) * 1e-9


_midi_init_host_timebase()


DEF MIDI_DEFAULT_QUEUE_SIZE = 4096


cdef class _MIDIReceiver:
    """Python-side state for one CoreMIDI receive endpoint.

    Either dispatches to a user callback on the CoreMIDI receive thread, or
    buffers events in a bounded deque that the owning thread drains with
    midi_input_poll().
    """
    cdef object callback
    cdef object queue
    cdef object lock
    cdef object event
    cdef unsigned long long dropped
    cdef unsigned long long errors
    cdef bint logged_error

    def __cinit__(self, object callback, int queue_size):
        self.callback = callback
        self.queue = None if callback is not None else _deque((), queue_size)
        self.lock = _threading.Lock()
        self.event = _threading.Event()
        self.dropped = 0
        self.errors = 0
        self.logged_error = False


# token -> _MIDIReceiver. Tokens are handed to CoreMIDI as the read proc
# refCon, so the receiver can be looked up without dereferencing a pointer
# that may have been freed by a concurrent dispose.
cdef dict _midi_receivers = {}
# MIDIPortRef / MIDIEndpointRef -> token
cdef dict _midi_object_tokens = {}
# MIDIClientRef -> set of refs owned by that client
cdef dict _midi_client_objects = {}
cdef object _midi_registry_lock = _threading.Lock()
cdef unsigned long long _midi_next_token = 0


def _midi_register_receiver(object callback, int queue_size):
    """Create a receiver and return the token used as the read proc refCon."""
    global _midi_next_token
    if callback is not None and not callable(callback):
        raise TypeError("callback must be callable or None")
    if queue_size < 1:
        raise ValueError("queue_size must be >= 1")
    receiver = _MIDIReceiver(callback, queue_size)
    with _midi_registry_lock:
        _midi_next_token += 1
        token = _midi_next_token
        _midi_receivers[token] = receiver
    return token


def _midi_bind_receiver(object token, long client, long obj):
    """Associate a created port or virtual destination with its receiver."""
    with _midi_registry_lock:
        _midi_object_tokens[obj] = token
        _midi_client_objects.setdefault(client, set()).add(obj)


def _midi_drop_token(object token):
    """Discard a receiver whose endpoint was never successfully created."""
    with _midi_registry_lock:
        _midi_receivers.pop(token, None)


def _midi_release_object(long obj):
    """Discard the receiver bound to a disposed port or virtual destination."""
    with _midi_registry_lock:
        token = _midi_object_tokens.pop(obj, None)
        if token is not None:
            _midi_receivers.pop(token, None)
        for refs in _midi_client_objects.values():
            refs.discard(obj)


def _midi_release_client(long client):
    """Discard every receiver owned by a disposed client.

    MIDIClientDispose implicitly disposes the client's ports and virtual
    endpoints, so their receivers must go with it.
    """
    with _midi_registry_lock:
        refs = _midi_client_objects.pop(client, None)
        if not refs:
            return
        for obj in refs:
            token = _midi_object_tokens.pop(obj, None)
            if token is not None:
                _midi_receivers.pop(token, None)


cdef _MIDIReceiver _midi_receiver_for(long obj):
    with _midi_registry_lock:
        token = _midi_object_tokens.get(obj)
        if token is None:
            return None
        return _midi_receivers.get(token)


cdef _MIDIReceiver _midi_receiver_for_token(unsigned long long token):
    with _midi_registry_lock:
        return _midi_receivers.get(token)


cdef void _midi_deliver(const cm.MIDIPacketList* pktlist,
                        unsigned long long token) noexcept:
    """Copy a packet list into Python objects and hand it to its receiver.

    Runs on the CoreMIDI receive thread with the GIL held. It must never let an
    exception escape back into the framework.
    """
    cdef cf.UInt32 i
    cdef cf.UInt32 num_packets
    cdef const cm.MIDIPacket* packet
    cdef const char* payload
    cdef _MIDIReceiver receiver
    cdef Py_ssize_t overflow

    receiver = _midi_receiver_for_token(token)
    if receiver is None:
        return

    num_packets = pktlist.numPackets
    packet = &pktlist.packet[0]
    events = []
    for i in range(num_packets):
        if packet.length > 0:
            payload = <const char*>packet.data
            events.append((<unsigned long long>packet.timeStamp,
                           payload[:packet.length]))
        packet = cm.MIDIPacketNext(packet)

    if not events:
        return

    if receiver.callback is not None:
        for timestamp, data in events:
            try:
                receiver.callback(data, timestamp)
            except BaseException:
                receiver.errors += 1
                if not receiver.logged_error:
                    receiver.logged_error = True
                    try:
                        logger.exception(
                            "MIDI receive callback raised; further errors are "
                            "counted but not logged")
                    except BaseException:
                        pass
        return

    with receiver.lock:
        overflow = len(events) - (receiver.queue.maxlen - len(receiver.queue))
        if overflow > 0:
            receiver.dropped += <unsigned long long>overflow
        receiver.queue.extend(events)
    receiver.event.set()


cdef void _midi_read_proc(const cm.MIDIPacketList* pktlist,
                          void* readProcRefCon,
                          void* srcConnRefCon) noexcept nogil:
    """CoreMIDI read proc installed on every input port and destination."""
    if pktlist == NULL:
        return
    with gil:
        _midi_deliver(pktlist, <unsigned long long><uintptr_t>readProcRefCon)


def midi_host_time_to_seconds(unsigned long long host_time) -> float:
    """Convert a CoreMIDI/CoreAudio host timestamp to seconds.

    Args:
        host_time: A mach absolute time value, e.g. a MIDI packet timestamp

    Returns:
        The timestamp expressed in seconds on the mach monotonic clock
    """
    return <double>host_time * _midi_host_tick_seconds


def midi_seconds_to_host_time(double seconds) -> int:
    """Convert a duration in seconds to host time ticks.

    Use this to schedule a message ahead of the current time::

        when = capi.midi_current_host_time() + capi.midi_seconds_to_host_time(0.05)
        capi.midi_send_data(port, dest, note_on, when)

    Args:
        seconds: A non-negative duration in seconds

    Returns:
        The equivalent number of mach absolute time ticks
    """
    if seconds <= 0.0 or _midi_host_tick_seconds <= 0.0:
        return 0
    return <unsigned long long>(seconds / _midi_host_tick_seconds)


def midi_current_host_time() -> int:
    """Get the current host time (mach absolute time) in ticks."""
    return mach_absolute_time()


def midi_input_poll(long obj, int max_events=0):
    """Drain MIDI events buffered for an input port or virtual destination.

    Args:
        obj: A MIDIPortRef from midi_input_port_create() or a MIDIEndpointRef
            from midi_destination_create(), created without a callback
        max_events: Maximum number of events to return, or 0 for all pending

    Returns:
        List of (host_time, data) tuples in arrival order, where host_time is a
        mach absolute timestamp and data is the raw MIDI bytes of one packet

    Raises:
        ValueError: If no receiver is registered for the object
    """
    cdef _MIDIReceiver receiver = _midi_receiver_for(obj)
    if receiver is None:
        raise ValueError(f"No MIDI receiver registered for object {obj}")
    if receiver.queue is None:
        # Callback-driven port: events were already delivered.
        return []

    events = []
    with receiver.lock:
        queue = receiver.queue
        if max_events <= 0 or max_events >= len(queue):
            events = list(queue)
            queue.clear()
        else:
            for _ in range(max_events):
                events.append(queue.popleft())
        if not queue:
            receiver.event.clear()
    return events


def midi_input_pending(long obj) -> int:
    """Get the number of MIDI events buffered for an input port or destination.

    Raises:
        ValueError: If no receiver is registered for the object
    """
    cdef _MIDIReceiver receiver = _midi_receiver_for(obj)
    if receiver is None:
        raise ValueError(f"No MIDI receiver registered for object {obj}")
    if receiver.queue is None:
        return 0
    with receiver.lock:
        return len(receiver.queue)


def midi_input_dropped(long obj) -> int:
    """Get the number of MIDI events dropped because the buffer was full.

    A non-zero result means the owning thread is not polling often enough, or
    that queue_size is too small for the incoming rate.

    Raises:
        ValueError: If no receiver is registered for the object
    """
    cdef _MIDIReceiver receiver = _midi_receiver_for(obj)
    if receiver is None:
        raise ValueError(f"No MIDI receiver registered for object {obj}")
    return receiver.dropped


def midi_input_wait(long obj, object timeout=None) -> bool:
    """Block until at least one MIDI event is buffered, or the timeout expires.

    Args:
        obj: A MIDIPortRef or MIDIEndpointRef created without a callback
        timeout: Maximum seconds to wait, or None to wait indefinitely

    Returns:
        True if events are available, False if the timeout expired

    Raises:
        ValueError: If no receiver is registered for the object
    """
    cdef _MIDIReceiver receiver = _midi_receiver_for(obj)
    if receiver is None:
        raise ValueError(f"No MIDI receiver registered for object {obj}")
    if receiver.queue is None:
        return False
    return bool(receiver.event.wait(timeout))


# Client functions

# Statuses MIDIClientCreate returns once this process\'s connection to
# MIDIServer has been invalidated. Undocumented; observed in the wild.
_MIDI_DEAD_CONNECTION_STATUSES = (-2, -304)

_MIDI_DEAD_CONNECTION_HINT = (
    "\n\nThis usually means this process lost its connection to MIDIServer. "
    "MIDIServer exits a few seconds after its last client disconnects, and "
    "that invalidates the connection of every process still running; CoreMIDI "
    "does not re-establish it, so every later MIDIClientCreate in this process "
    "fails the same way. Keep one MIDI client alive for as long as your "
    "program may need MIDI, rather than disposing the last one between uses. "
    "An already-affected process has to be restarted."
)


def _midi_client_create_message(int status):
    """Build the error message for a failed MIDIClientCreate.

    Separate from the call itself so the diagnostic can be tested: reproducing
    the real failure means letting MIDIServer exit, which cannot be done from a
    process that is holding a client open.
    """
    message = format_osstatus_error(status, "MIDIClientCreate")
    if status in _MIDI_DEAD_CONNECTION_STATUSES:
        message += _MIDI_DEAD_CONNECTION_HINT
    return message


def midi_client_create(str name):
    """Create a MIDI client.

    Args:
        name: The client's name

    Returns:
        MIDIClientRef handle

    Raises:
        RuntimeError: If client creation fails
    """
    cdef bytes name_bytes = name.encode('utf-8')
    cdef cf.CFStringRef cf_name = cf.CFStringCreateWithCString(
        cf.kCFAllocatorDefault, name_bytes, cf.kCFStringEncodingUTF8)
    cdef cm.MIDIClientRef client
    cdef cf.OSStatus status

    if not cf_name:
        raise MemoryError("Could not create CFString from name")

    try:
        status = cm.MIDIClientCreate(cf_name, NULL, NULL, &client)
        if status != 0:
            raise RuntimeError(_midi_client_create_message(status))
        return <long>client
    finally:
        cf.CFRelease(cf_name)

def midi_client_dispose(long client):
    """Dispose a MIDI client.

    Args:
        client: The MIDIClientRef to dispose

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If disposal fails
    """
    cdef cm.MIDIClientRef ref = <cm.MIDIClientRef>client
    cdef cf.OSStatus status
    # Release the GIL: MIDIClientDispose waits for in-flight read proc calls to
    # return, and _midi_read_proc blocks on `with gil:`. Holding the GIL here
    # would deadlock against any packet still on its way to one of this
    # client's input ports or virtual destinations.
    with nogil:
        status = cm.MIDIClientDispose(ref)
    # Disposing the client also disposes its ports and virtual endpoints, so
    # their receivers go too. Done after the call returns, when CoreMIDI
    # guarantees no further read proc invocations.
    _midi_release_client(client)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MIDIClientDispose"))
    return status

# Port functions

def midi_input_port_create(long client, str port_name, object callback=None,
                           int queue_size=MIDI_DEFAULT_QUEUE_SIZE):
    """Create a MIDI input port.

    Args:
        client: The MIDIClientRef
        port_name: Name for the input port
        callback: Optional callable invoked as callback(data, host_time) for
            each incoming packet. It runs on the CoreMIDI receive thread, so it
            must be short and must not block. When omitted, packets are
            buffered instead and retrieved with midi_input_poll().
        queue_size: Maximum number of buffered events when no callback is given.
            Once full, the oldest events are discarded and counted by
            midi_input_dropped().

    Returns:
        MIDIPortRef handle

    Raises:
        RuntimeError: If port creation fails
    """
    cdef bytes port_name_bytes = port_name.encode('utf-8')
    cdef cf.CFStringRef cf_name = cf.CFStringCreateWithCString(
        cf.kCFAllocatorDefault, port_name_bytes, cf.kCFStringEncodingUTF8)
    cdef cm.MIDIPortRef port
    cdef cf.OSStatus status

    if not cf_name:
        raise MemoryError("Could not create CFString from port name")

    token = _midi_register_receiver(callback, queue_size)
    try:
        status = cm.MIDIInputPortCreate(
            <cm.MIDIClientRef>client, cf_name, _midi_read_proc,
            <void*><uintptr_t><unsigned long long>token, &port)
        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "MIDIInputPortCreate"))
        _midi_bind_receiver(token, client, <long>port)
        return <long>port
    except BaseException:
        _midi_drop_token(token)
        raise
    finally:
        cf.CFRelease(cf_name)

def midi_output_port_create(long client, str port_name):
    """Create a MIDI output port.

    Args:
        client: The MIDIClientRef
        port_name: Name for the output port

    Returns:
        MIDIPortRef handle

    Raises:
        RuntimeError: If port creation fails
    """
    cdef bytes port_name_bytes = port_name.encode('utf-8')
    cdef cf.CFStringRef cf_name = cf.CFStringCreateWithCString(
        cf.kCFAllocatorDefault, port_name_bytes, cf.kCFStringEncodingUTF8)
    cdef cm.MIDIPortRef port
    cdef cf.OSStatus status

    if not cf_name:
        raise MemoryError("Could not create CFString from port name")

    try:
        status = cm.MIDIOutputPortCreate(
            <cm.MIDIClientRef>client, cf_name, &port)
        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "MIDIOutputPortCreate"))
        return <long>port
    finally:
        cf.CFRelease(cf_name)

def midi_port_dispose(long port):
    """Dispose a MIDI port.

    Args:
        port: The MIDIPortRef to dispose

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If disposal fails
    """
    cdef cm.MIDIPortRef ref = <cm.MIDIPortRef>port
    cdef cf.OSStatus status
    # Release the GIL, as in midi_client_dispose: this call waits for any
    # in-flight read proc, which needs the GIL to deliver its packet.
    with nogil:
        status = cm.MIDIPortDispose(ref)
    _midi_release_object(port)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MIDIPortDispose"))
    return status

def midi_port_connect_source(long port, long source):
    """Connect a source to an input port.

    Args:
        port: The MIDIPortRef (input port)
        source: The MIDIEndpointRef (source endpoint)

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If connection fails
    """
    cdef cf.OSStatus status = cm.MIDIPortConnectSource(
        <cm.MIDIPortRef>port, <cm.MIDIEndpointRef>source, NULL)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MIDIPortConnectSource"))
    return status

def midi_port_disconnect_source(long port, long source):
    """Disconnect a source from an input port.

    Args:
        port: The MIDIPortRef (input port)
        source: The MIDIEndpointRef (source endpoint)

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If disconnection fails
    """
    cdef cf.OSStatus status = cm.MIDIPortDisconnectSource(
        <cm.MIDIPortRef>port, <cm.MIDIEndpointRef>source)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MIDIPortDisconnectSource"))
    return status

# Device and endpoint discovery

def midi_get_number_of_devices():
    """Get the number of MIDI devices in the system.

    Returns:
        Number of devices
    """
    return cm.MIDIGetNumberOfDevices()

def midi_get_device(int device_index) -> int:
    """Get a device by index.

    Args:
        device_index: Zero-based device index

    Returns:
        MIDIDeviceRef handle

    Raises:
        ValueError: If index is out of range
    """
    cdef int num_devices = cm.MIDIGetNumberOfDevices()
    if device_index < 0 or device_index >= num_devices:
        raise ValueError(f"Device index {device_index} out of range (0-{num_devices-1})")

    cdef cm.MIDIDeviceRef device = cm.MIDIGetDevice(<cf.UInt32>device_index)
    return <long>device

def midi_device_get_number_of_entities(long device):
    """Get the number of entities in a device.

    Args:
        device: The MIDIDeviceRef

    Returns:
        Number of entities
    """
    return cm.MIDIDeviceGetNumberOfEntities(<cm.MIDIDeviceRef>device)

def midi_device_get_entity(long device, int entity_index):
    """Get an entity from a device by index.

    Args:
        device: The MIDIDeviceRef
        entity_index: Zero-based entity index

    Returns:
        MIDIEntityRef handle

    Raises:
        ValueError: If index is out of range
    """
    cdef int num_entities = cm.MIDIDeviceGetNumberOfEntities(<cm.MIDIDeviceRef>device)
    if entity_index < 0 or entity_index >= num_entities:
        raise ValueError(f"Entity index {entity_index} out of range (0-{num_entities-1})")

    cdef cm.MIDIEntityRef entity = cm.MIDIDeviceGetEntity(
        <cm.MIDIDeviceRef>device, <cf.UInt32>entity_index)
    return <long>entity

def midi_entity_get_number_of_sources(long entity):
    """Get the number of sources in an entity.

    Args:
        entity: The MIDIEntityRef

    Returns:
        Number of sources
    """
    return cm.MIDIEntityGetNumberOfSources(<cm.MIDIEntityRef>entity)

def midi_entity_get_source(long entity, int source_index):
    """Get a source from an entity by index.

    Args:
        entity: The MIDIEntityRef
        source_index: Zero-based source index

    Returns:
        MIDIEndpointRef handle

    Raises:
        ValueError: If index is out of range
    """
    cdef int num_sources = cm.MIDIEntityGetNumberOfSources(<cm.MIDIEntityRef>entity)
    if source_index < 0 or source_index >= num_sources:
        raise ValueError(f"Source index {source_index} out of range (0-{num_sources-1})")

    cdef cm.MIDIEndpointRef source = cm.MIDIEntityGetSource(
        <cm.MIDIEntityRef>entity, <cf.UInt32>source_index)
    return <long>source

def midi_entity_get_number_of_destinations(long entity):
    """Get the number of destinations in an entity.

    Args:
        entity: The MIDIEntityRef

    Returns:
        Number of destinations
    """
    return cm.MIDIEntityGetNumberOfDestinations(<cm.MIDIEntityRef>entity)

def midi_entity_get_destination(long entity, int dest_index):
    """Get a destination from an entity by index.

    Args:
        entity: The MIDIEntityRef
        dest_index: Zero-based destination index

    Returns:
        MIDIEndpointRef handle

    Raises:
        ValueError: If index is out of range
    """
    cdef int num_dests = cm.MIDIEntityGetNumberOfDestinations(<cm.MIDIEntityRef>entity)
    if dest_index < 0 or dest_index >= num_dests:
        raise ValueError(f"Destination index {dest_index} out of range (0-{num_dests-1})")

    cdef cm.MIDIEndpointRef dest = cm.MIDIEntityGetDestination(
        <cm.MIDIEntityRef>entity, <cf.UInt32>dest_index)
    return <long>dest

def midi_get_number_of_sources():
    """Get the total number of MIDI sources in the system.

    Returns:
        Number of sources
    """
    return cm.MIDIGetNumberOfSources()

def midi_get_source(int source_index) -> int:
    """Get a source by system-wide index.

    Args:
        source_index: Zero-based source index

    Returns:
        MIDIEndpointRef handle

    Raises:
        ValueError: If index is out of range
    """
    cdef int num_sources = cm.MIDIGetNumberOfSources()
    if source_index < 0 or source_index >= num_sources:
        raise ValueError(f"Source index {source_index} out of range (0-{num_sources-1})")

    cdef cm.MIDIEndpointRef source = cm.MIDIGetSource(<cf.UInt32>source_index)
    return <long>source

def midi_get_number_of_destinations():
    """Get the total number of MIDI destinations in the system.

    Returns:
        Number of destinations
    """
    return cm.MIDIGetNumberOfDestinations()

def midi_get_destination(int dest_index):
    """Get a destination by system-wide index.

    Args:
        dest_index: Zero-based destination index

    Returns:
        MIDIEndpointRef handle

    Raises:
        ValueError: If index is out of range
    """
    cdef int num_dests = cm.MIDIGetNumberOfDestinations()
    if dest_index < 0 or dest_index >= num_dests:
        raise ValueError(f"Destination index {dest_index} out of range (0-{num_dests-1})")

    cdef cm.MIDIEndpointRef dest = cm.MIDIGetDestination(<cf.UInt32>dest_index)
    return <long>dest

# Virtual endpoint functions

def midi_source_create(long client, str name):
    """Create a virtual MIDI source.

    Args:
        client: The MIDIClientRef
        name: Name for the virtual source

    Returns:
        MIDIEndpointRef handle

    Raises:
        RuntimeError: If source creation fails
    """
    cdef bytes name_bytes = name.encode('utf-8')
    cdef cf.CFStringRef cf_name = cf.CFStringCreateWithCString(
        cf.kCFAllocatorDefault, name_bytes, cf.kCFStringEncodingUTF8)
    cdef cm.MIDIEndpointRef source
    cdef cf.OSStatus status

    if not cf_name:
        raise MemoryError("Could not create CFString from name")

    try:
        status = cm.MIDISourceCreate(<cm.MIDIClientRef>client, cf_name, &source)
        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "MIDISourceCreate"))
        return <long>source
    finally:
        cf.CFRelease(cf_name)

def midi_destination_create(long client, str name, object callback=None,
                            int queue_size=MIDI_DEFAULT_QUEUE_SIZE):
    """Create a virtual MIDI destination.

    Args:
        client: The MIDIClientRef
        name: Name for the virtual destination
        callback: Optional callable invoked as callback(data, host_time) for
            each incoming packet, on the CoreMIDI receive thread. When omitted,
            packets are buffered and retrieved with midi_input_poll().
        queue_size: Maximum number of buffered events when no callback is given

    Returns:
        MIDIEndpointRef handle

    Raises:
        RuntimeError: If destination creation fails
    """
    cdef bytes name_bytes = name.encode('utf-8')
    cdef cf.CFStringRef cf_name = cf.CFStringCreateWithCString(
        cf.kCFAllocatorDefault, name_bytes, cf.kCFStringEncodingUTF8)
    cdef cm.MIDIEndpointRef dest
    cdef cf.OSStatus status

    if not cf_name:
        raise MemoryError("Could not create CFString from name")

    token = _midi_register_receiver(callback, queue_size)
    try:
        status = cm.MIDIDestinationCreate(
            <cm.MIDIClientRef>client, cf_name, _midi_read_proc,
            <void*><uintptr_t><unsigned long long>token, &dest)
        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "MIDIDestinationCreate"))
        _midi_bind_receiver(token, client, <long>dest)
        return <long>dest
    except BaseException:
        _midi_drop_token(token)
        raise
    finally:
        cf.CFRelease(cf_name)

def midi_endpoint_dispose(long endpoint):
    """Dispose a virtual MIDI endpoint.

    Args:
        endpoint: The MIDIEndpointRef to dispose

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If disposal fails
    """
    cdef cm.MIDIEndpointRef ref = <cm.MIDIEndpointRef>endpoint
    cdef cf.OSStatus status
    # Release the GIL, as in midi_client_dispose: a virtual destination may
    # have a packet in flight, and its read proc needs the GIL to deliver it.
    with nogil:
        status = cm.MIDIEndpointDispose(ref)
    _midi_release_object(endpoint)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MIDIEndpointDispose"))
    return status

# Property functions

def midi_object_get_string_property(long obj, str property_name):
    """Get a string property from a MIDI object.

    Args:
        obj: The MIDIObjectRef
        property_name: Name of the property to get

    Returns:
        String value of the property

    Raises:
        RuntimeError: If getting property fails
        ValueError: If property name conversion fails
    """
    cdef cf.CFStringRef cf_prop_name
    cdef cf.CFStringRef cf_value
    cdef cf.OSStatus status
    cdef char* c_str
    cdef cf.CFIndex length
    cdef cf.CFIndex max_size
    cdef char* buffer

    cf_prop_name = cf.CFStringCreateWithCString(
        cf.kCFAllocatorDefault, property_name.encode('utf-8'), cf.kCFStringEncodingUTF8)

    if not cf_prop_name:
        raise ValueError("Could not create CFString from property name")

    try:
        status = cm.MIDIObjectGetStringProperty(
            <cm.MIDIObjectRef>obj, cf_prop_name, &cf_value)
        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "MIDIObjectGetStringProperty"))

        # Convert CFString to Python string
        c_str = <char*>cf.CFStringGetCStringPtr(cf_value, cf.kCFStringEncodingUTF8)
        if c_str:
            result = c_str.decode('utf-8')
        else:
            # Fallback for when direct pointer isn't available
            length = cf.CFStringGetLength(cf_value)
            max_size = cf.CFStringGetMaximumSizeForEncoding(length, cf.kCFStringEncodingUTF8) + 1
            buffer = <char*>malloc(max_size)
            if not buffer:
                cf.CFRelease(cf_value)
                raise MemoryError("Could not allocate buffer for string conversion")
            try:
                if cf.CFStringGetCString(cf_value, buffer, max_size, cf.kCFStringEncodingUTF8):
                    result = buffer.decode('utf-8')
                else:
                    cf.CFRelease(cf_value)
                    raise RuntimeError("Could not convert CFString to C string")
            finally:
                free(buffer)

        cf.CFRelease(cf_value)
        return result
    finally:
        cf.CFRelease(cf_prop_name)

def midi_object_get_integer_property(long obj, str property_name):
    """Get an integer property from a MIDI object.

    Args:
        obj: The MIDIObjectRef
        property_name: Name of the property to get

    Returns:
        Integer value of the property

    Raises:
        RuntimeError: If getting property fails
        ValueError: If property name conversion fails
    """
    cdef bytes prop_bytes = property_name.encode('utf-8')
    cdef cf.CFStringRef cf_prop_name = cf.CFStringCreateWithCString(
        cf.kCFAllocatorDefault, prop_bytes, cf.kCFStringEncodingUTF8)
    cdef ca.SInt32 value
    cdef cf.OSStatus status

    if not cf_prop_name:
        raise ValueError("Could not create CFString from property name")

    try:
        status = cm.MIDIObjectGetIntegerProperty(
            <cm.MIDIObjectRef>obj, cf_prop_name, &value)
        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "MIDIObjectGetIntegerProperty"))
        return value
    finally:
        cf.CFRelease(cf_prop_name)

def midi_object_set_string_property(long obj, str property_name, str value):
    """Set a string property on a MIDI object.

    Args:
        obj: The MIDIObjectRef
        property_name: Name of the property to set
        value: String value to set

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If setting property fails
        ValueError: If string conversion fails
    """
    cdef bytes prop_bytes = property_name.encode('utf-8')
    cdef cf.CFStringRef cf_prop_name = cf.CFStringCreateWithCString(
        cf.kCFAllocatorDefault, prop_bytes, cf.kCFStringEncodingUTF8)
    cdef bytes value_bytes = value.encode('utf-8')
    cdef cf.CFStringRef cf_value = cf.CFStringCreateWithCString(
        cf.kCFAllocatorDefault, value_bytes, cf.kCFStringEncodingUTF8)
    cdef cf.OSStatus status

    if not cf_prop_name:
        raise ValueError("Could not create CFString from property name")
    if not cf_value:
        cf.CFRelease(cf_prop_name)
        raise ValueError("Could not create CFString from value")

    try:
        status = cm.MIDIObjectSetStringProperty(
            <cm.MIDIObjectRef>obj, cf_prop_name, cf_value)
        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "MIDIObjectSetStringProperty"))
        return status
    finally:
        cf.CFRelease(cf_prop_name)
        cf.CFRelease(cf_value)

def midi_object_set_integer_property(long obj, str property_name, int value):
    """Set an integer property on a MIDI object.

    Args:
        obj: The MIDIObjectRef
        property_name: Name of the property to set
        value: Integer value to set

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If setting property fails
        ValueError: If property name conversion fails
    """
    cdef bytes prop_bytes = property_name.encode('utf-8')
    cdef cf.CFStringRef cf_prop_name = cf.CFStringCreateWithCString(
        cf.kCFAllocatorDefault, prop_bytes, cf.kCFStringEncodingUTF8)
    cdef cf.OSStatus status

    if not cf_prop_name:
        raise ValueError("Could not create CFString from property name")

    try:
        status = cm.MIDIObjectSetIntegerProperty(
            <cm.MIDIObjectRef>obj, cf_prop_name, <ca.SInt32>value)
        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "MIDIObjectSetIntegerProperty"))
        return status
    finally:
        cf.CFRelease(cf_prop_name)

# Convenience functions for getting common properties

def midi_object_get_name(long obj):
    """Get the name of a MIDI object (device, entity, or endpoint).

    Args:
        obj: The MIDIObjectRef (device, entity, or endpoint)

    Returns:
        String name of the object, or None if no name is set

    Raises:
        RuntimeError: If getting the name fails
    """
    cdef cf.CFStringRef cf_value
    cdef cf.OSStatus status
    cdef char* c_str
    cdef cf.CFIndex length
    cdef cf.CFIndex max_size
    cdef char* buffer

    status = cm.MIDIObjectGetStringProperty(
        <cm.MIDIObjectRef>obj, cm.kMIDIPropertyName, &cf_value)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MIDIObjectGetStringProperty"))

    try:
        # Convert CFString to Python string
        c_str = <char*>cf.CFStringGetCStringPtr(cf_value, cf.kCFStringEncodingUTF8)
        if c_str:
            result = c_str.decode('utf-8')
        else:
            # Fallback for when direct pointer isn't available
            length = cf.CFStringGetLength(cf_value)
            max_size = cf.CFStringGetMaximumSizeForEncoding(length, cf.kCFStringEncodingUTF8) + 1
            buffer = <char*>malloc(max_size)
            if not buffer:
                raise MemoryError("Could not allocate buffer for string conversion")
            try:
                if cf.CFStringGetCString(cf_value, buffer, max_size, cf.kCFStringEncodingUTF8):
                    result = buffer.decode('utf-8')
                else:
                    raise RuntimeError("Could not convert CFString to C string")
            finally:
                free(buffer)

        return result
    finally:
        cf.CFRelease(cf_value)

def midi_device_get_name(long device):
    """Get the name of a MIDI device.

    Args:
        device: The MIDIDeviceRef

    Returns:
        String name of the device, or None if no name is set

    Raises:
        RuntimeError: If getting the device name fails
    """
    return midi_object_get_name(device)

def midi_endpoint_get_name(long endpoint):
    """Get the name of a MIDI endpoint (source or destination).

    Args:
        endpoint: The MIDIEndpointRef

    Returns:
        String name of the endpoint, or None if no name is set

    Raises:
        RuntimeError: If getting the endpoint name fails
    """
    return midi_object_get_name(endpoint)

def midi_entity_get_name(long entity):
    """Get the name of a MIDI entity.

    Args:
        entity: The MIDIEntityRef

    Returns:
        String name of the entity, or None if no name is set

    Raises:
        RuntimeError: If getting the entity name fails
    """
    return midi_object_get_name(entity)

def midi_object_get_manufacturer(long obj):
    """Get the manufacturer of a MIDI object.

    Args:
        obj: The MIDIObjectRef (device or endpoint)

    Returns:
        String manufacturer name, or None if not set

    Raises:
        RuntimeError: If getting the manufacturer fails
    """
    cdef cf.CFStringRef cf_value
    cdef cf.OSStatus status
    cdef char* c_str
    cdef cf.CFIndex length
    cdef cf.CFIndex max_size
    cdef char* buffer

    status = cm.MIDIObjectGetStringProperty(
        <cm.MIDIObjectRef>obj, cm.kMIDIPropertyManufacturer, &cf_value)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MIDIObjectGetStringProperty"))

    try:
        # Convert CFString to Python string
        c_str = <char*>cf.CFStringGetCStringPtr(cf_value, cf.kCFStringEncodingUTF8)
        if c_str:
            result = c_str.decode('utf-8')
        else:
            # Fallback for when direct pointer isn't available
            length = cf.CFStringGetLength(cf_value)
            max_size = cf.CFStringGetMaximumSizeForEncoding(length, cf.kCFStringEncodingUTF8) + 1
            buffer = <char*>malloc(max_size)
            if not buffer:
                raise MemoryError("Could not allocate buffer for string conversion")
            try:
                if cf.CFStringGetCString(cf_value, buffer, max_size, cf.kCFStringEncodingUTF8):
                    result = buffer.decode('utf-8')
                else:
                    raise RuntimeError("Could not convert CFString to C string")
            finally:
                free(buffer)

        return result
    finally:
        cf.CFRelease(cf_value)

def midi_object_get_model(long obj):
    """Get the model of a MIDI object.

    Args:
        obj: The MIDIObjectRef (device or endpoint)

    Returns:
        String model name, or None if not set

    Raises:
        RuntimeError: If getting the model fails
    """
    cdef cf.CFStringRef cf_value
    cdef cf.OSStatus status
    cdef char* c_str
    cdef cf.CFIndex length
    cdef cf.CFIndex max_size
    cdef char* buffer

    status = cm.MIDIObjectGetStringProperty(
        <cm.MIDIObjectRef>obj, cm.kMIDIPropertyModel, &cf_value)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MIDIObjectGetStringProperty"))

    try:
        # Convert CFString to Python string
        c_str = <char*>cf.CFStringGetCStringPtr(cf_value, cf.kCFStringEncodingUTF8)
        if c_str:
            result = c_str.decode('utf-8')
        else:
            # Fallback for when direct pointer isn't available
            length = cf.CFStringGetLength(cf_value)
            max_size = cf.CFStringGetMaximumSizeForEncoding(length, cf.kCFStringEncodingUTF8) + 1
            buffer = <char*>malloc(max_size)
            if not buffer:
                raise MemoryError("Could not allocate buffer for string conversion")
            try:
                if cf.CFStringGetCString(cf_value, buffer, max_size, cf.kCFStringEncodingUTF8):
                    result = buffer.decode('utf-8')
                else:
                    raise RuntimeError("Could not convert CFString to C string")
            finally:
                free(buffer)

        return result
    finally:
        cf.CFRelease(cf_value)

# Send functions with simplified packet creation

def midi_send_data(long port, long destination, bytes data,
                   unsigned long long timestamp=0):
    """Send MIDI data to a destination.

    Args:
        port: The MIDIPortRef (output port)
        destination: The MIDIEndpointRef (destination endpoint)
        data: MIDI data bytes to send
        timestamp: MIDI timestamp (default 0 for immediate)

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If sending fails
        ValueError: If data is too large
    """
    cdef size_t pktlist_size
    cdef cm.MIDIPacketList* pktlist
    cdef cm.MIDIPacket* packet
    cdef cf.OSStatus status

    if len(data) > 256:
        raise ValueError("MIDI data too large (max 256 bytes)")

    # Create a packet list with one packet
    pktlist_size = sizeof(cm.MIDIPacketList) + len(data)
    pktlist = <cm.MIDIPacketList*>malloc(pktlist_size)
    if not pktlist:
        raise MemoryError("Could not allocate packet list")

    try:
        # Initialize packet list
        packet = cm.MIDIPacketListInit(pktlist)

        # Add our data to the packet
        packet = cm.MIDIPacketListAdd(
            pktlist, pktlist_size, packet,
            <cm.MIDITimeStamp>timestamp,
            <cf.UInt32>len(data),
            <const cf.UInt8*><char*>data)

        if not packet:
            raise RuntimeError("Could not add packet to packet list")

        # Send the packet list. This deliberately keeps the GIL, unlike the
        # dispose calls: MIDISend is a non-blocking hand-off to the MIDI
        # server (a few microseconds), so wrapping it in a GIL release would
        # add a reacquisition to every send. Measured against a CPU-bound
        # Python thread, that took p99 send latency from 0.01ms to 6.3ms and
        # made a 1 kHz note stream drop messages.
        status = cm.MIDISend(
            <cm.MIDIPortRef>port,
            <cm.MIDIEndpointRef>destination,
            pktlist)

        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "MIDISend"))
        return status

    finally:
        free(pktlist)

def midi_received(long source, bytes data, unsigned long long timestamp=0):
    """Distribute MIDI data from a virtual source to everything connected to it.

    This is the counterpart of midi_send_data() for virtual sources created
    with midi_source_create(): it makes the endpoint behave as if a device had
    just produced the given bytes.

    Args:
        source: The MIDIEndpointRef of a virtual source
        data: MIDI data bytes to distribute
        timestamp: MIDI host timestamp (default 0 for immediate)

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If distribution fails
        ValueError: If data is too large
    """
    cdef size_t pktlist_size
    cdef cm.MIDIPacketList* pktlist
    cdef cm.MIDIPacket* packet
    cdef cf.OSStatus status

    if len(data) > 256:
        raise ValueError("MIDI data too large (max 256 bytes)")

    pktlist_size = sizeof(cm.MIDIPacketList) + len(data)
    pktlist = <cm.MIDIPacketList*>malloc(pktlist_size)
    if not pktlist:
        raise MemoryError("Could not allocate packet list")

    try:
        packet = cm.MIDIPacketListInit(pktlist)
        packet = cm.MIDIPacketListAdd(
            pktlist, pktlist_size, packet,
            <cm.MIDITimeStamp>timestamp,
            <cf.UInt32>len(data),
            <const cf.UInt8*><char*>data)

        if not packet:
            raise RuntimeError("Could not add packet to packet list")

        # Keeps the GIL, for the reason given in midi_send_data().
        status = cm.MIDIReceived(<cm.MIDIEndpointRef>source, pktlist)

        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "MIDIReceived"))
        return status

    finally:
        free(pktlist)

# Constants and helpers

def get_midi_error_invalid_client():
    """Get the kMIDIInvalidClient error constant."""
    return cm.kMIDIInvalidClient

def get_midi_error_invalid_port():
    """Get the kMIDIInvalidPort error constant."""
    return cm.kMIDIInvalidPort

def get_midi_error_wrong_endpoint_type():
    """Get the kMIDIWrongEndpointType error constant."""
    return cm.kMIDIWrongEndpointType

def get_midi_error_no_connection():
    """Get the kMIDINoConnection error constant."""
    return cm.kMIDINoConnection

def get_midi_error_unknown_endpoint():
    """Get the kMIDIUnknownEndpoint error constant."""
    return cm.kMIDIUnknownEndpoint

def get_midi_error_unknown_property():
    """Get the kMIDIUnknownProperty error constant."""
    return cm.kMIDIUnknownProperty

def get_midi_error_wrong_property_type():
    """Get the kMIDIWrongPropertyType error constant."""
    return cm.kMIDIWrongPropertyType

def get_midi_error_no_current_setup():
    """Get the kMIDINoCurrentSetup error constant."""
    return cm.kMIDINoCurrentSetup

def get_midi_error_message_send_err():
    """Get the kMIDIMessageSendErr error constant."""
    return cm.kMIDIMessageSendErr

def get_midi_error_server_start_err():
    """Get the kMIDIServerStartErr error constant."""
    return cm.kMIDIServerStartErr

def get_midi_error_setup_format_err():
    """Get the kMIDISetupFormatErr error constant."""
    return cm.kMIDISetupFormatErr

def get_midi_error_wrong_thread():
    """Get the kMIDIWrongThread error constant."""
    return cm.kMIDIWrongThread

def get_midi_error_object_not_found():
    """Get the kMIDIObjectNotFound error constant."""
    return cm.kMIDIObjectNotFound

def get_midi_error_id_not_unique():
    """Get the kMIDIIDNotUnique error constant."""
    return cm.kMIDIIDNotUnique

def get_midi_error_not_permitted():
    """Get the kMIDINotPermitted error constant."""
    return cm.kMIDINotPermitted

def get_midi_error_unknown_error():
    """Get the kMIDIUnknownError error constant."""
    return cm.kMIDIUnknownError

def get_midi_object_type_other():
    """Get the kMIDIObjectType_Other constant."""
    return cm.kMIDIObjectType_Other

def get_midi_object_type_device():
    """Get the kMIDIObjectType_Device constant."""
    return cm.kMIDIObjectType_Device

def get_midi_object_type_entity():
    """Get the kMIDIObjectType_Entity constant."""
    return cm.kMIDIObjectType_Entity

def get_midi_object_type_source():
    """Get the kMIDIObjectType_Source constant."""
    return cm.kMIDIObjectType_Source

def get_midi_object_type_destination():
    """Get the kMIDIObjectType_Destination constant."""
    return cm.kMIDIObjectType_Destination

def get_midi_object_type_external_device():
    """Get the kMIDIObjectType_ExternalDevice constant."""
    return cm.kMIDIObjectType_ExternalDevice

def get_midi_object_type_external_entity():
    """Get the kMIDIObjectType_ExternalEntity constant."""
    return cm.kMIDIObjectType_ExternalEntity

def get_midi_object_type_external_source():
    """Get the kMIDIObjectType_ExternalSource constant."""
    return cm.kMIDIObjectType_ExternalSource

def get_midi_object_type_external_destination():
    """Get the kMIDIObjectType_ExternalDestination constant."""
    return cm.kMIDIObjectType_ExternalDestination

def get_midi_protocol_1_0():
    """Get the kMIDIProtocol_1_0 constant."""
    return cm.kMIDIProtocol_1_0

def get_midi_protocol_2_0():
    """Get the kMIDIProtocol_2_0 constant."""
    return cm.kMIDIProtocol_2_0

# Common property name helpers

def get_midi_property_name():
    """Get the 'name' property key."""
    return "name"

def get_midi_property_manufacturer():
    """Get the 'manufacturer' property key."""
    return "manufacturer"

def get_midi_property_model():
    """Get the 'model' property key."""
    return "model"

def get_midi_property_unique_id():
    """Get the 'uniqueID' property key."""
    return "uniqueID"

def get_midi_property_device_id():
    """Get the 'deviceID' property key."""
    return "deviceID"

def get_midi_property_receive_channels():
    """Get the 'receiveChannels' property key."""
    return "receiveChannels"

def get_midi_property_transmit_channels():
    """Get the 'transmitChannels' property key."""
    return "transmitChannels"

def get_midi_property_offline():
    """Get the 'offline' property key."""
    return "offline"

def get_midi_property_private():
    """Get the 'private' property key."""
    return "private"

def get_midi_property_driver_owner():
    """Get the 'driverOwner' property key."""
    return "driverOwner"

def get_midi_property_display_name():
    """Get the 'displayName' property key."""
    return "displayName"


# MIDI Messages (Universal MIDI Packet) Functions

def midi_message_type_for_up_word(int word):
    """Get the message type from a Universal MIDI Packet word.

    Args:
        word: 32-bit Universal MIDI Packet word

    Returns:
        MIDIMessageType enum value
    """
    return cm.MIDIMessageTypeForUPWord(<cf.UInt32>word)

# MIDI 1.0 Universal MIDI Packet Functions

def midi1_up_channel_voice_message(int group, int status, int channel, int data1, int data2):
    """Create a MIDI 1.0 Universal Packet channel voice message.

    Args:
        group: MIDI group (0-15)
        status: MIDI status nibble
        channel: MIDI channel (0-15)
        data1: First data byte
        data2: Second data byte

    Returns:
        32-bit MIDI message
    """
    return cm.MIDI1UPChannelVoiceMessage(<cf.UInt8>group, <cf.UInt8>status,
                                           <cf.UInt8>channel, <cf.UInt8>data1, <cf.UInt8>data2)

def midi1_up_note_off(int group, int channel, int note_number, int velocity):
    """Create a MIDI 1.0 Universal Packet Note Off message.

    Args:
        group: MIDI group (0-15)
        channel: MIDI channel (0-15)
        note_number: Note number (0-127)
        velocity: Note velocity (0-127)

    Returns:
        32-bit MIDI message
    """
    return cm.MIDI1UPNoteOff(<cf.UInt8>group, <cf.UInt8>channel,
                               <cf.UInt8>note_number, <cf.UInt8>velocity)

def midi1_up_note_on(int group, int channel, int note_number, int velocity):
    """Create a MIDI 1.0 Universal Packet Note On message.

    Args:
        group: MIDI group (0-15)
        channel: MIDI channel (0-15)
        note_number: Note number (0-127)
        velocity: Note velocity (0-127)

    Returns:
        32-bit MIDI message
    """
    return cm.MIDI1UPNoteOn(<cf.UInt8>group, <cf.UInt8>channel,
                              <cf.UInt8>note_number, <cf.UInt8>velocity)

def midi1_up_control_change(int group, int channel, int index, int data):
    """Create a MIDI 1.0 Universal Packet Control Change message.

    Args:
        group: MIDI group (0-15)
        channel: MIDI channel (0-15)
        index: Controller number (0-127)
        data: Controller value (0-127)

    Returns:
        32-bit MIDI message
    """
    return cm.MIDI1UPControlChange(<cf.UInt8>group, <cf.UInt8>channel,
                                     <cf.UInt8>index, <cf.UInt8>data)

def midi1_up_pitch_bend(int group, int channel, int lsb, int msb):
    """Create a MIDI 1.0 Universal Packet Pitch Bend message.

    Args:
        group: MIDI group (0-15)
        channel: MIDI channel (0-15)
        lsb: Pitch bend LSB (0-127)
        msb: Pitch bend MSB (0-127)

    Returns:
        32-bit MIDI message
    """
    return cm.MIDI1UPPitchBend(<cf.UInt8>group, <cf.UInt8>channel,
                                 <cf.UInt8>lsb, <cf.UInt8>msb)

def midi1_up_system_common(int group, int status, int byte1, int byte2):
    """Create a MIDI 1.0 Universal Packet System Common message.

    Args:
        group: MIDI group (0-15)
        status: System status byte
        byte1: First data byte
        byte2: Second data byte

    Returns:
        32-bit MIDI message
    """
    return cm.MIDI1UPSystemCommon(<cf.UInt8>group, <cf.UInt8>status,
                                    <cf.UInt8>byte1, <cf.UInt8>byte2)

def midi1_up_sysex(int group, int status, int bytes_used, int byte1, int byte2, int byte3, int byte4, int byte5, int byte6):
    """Create a MIDI 1.0 Universal Packet SysEx message.

    Args:
        group: MIDI group (0-15)
        status: SysEx status nibble
        bytes_used: Number of data bytes used (0-6)
        byte1-byte6: SysEx data bytes

    Returns:
        Tuple of (word0, word1) for 64-bit MIDI message
    """
    cdef cm.MIDIMessage_64 msg = cm.MIDI1UPSysEx(<cf.UInt8>group, <cf.UInt8>status, <cf.UInt8>bytes_used,
                                                      <cf.UInt8>byte1, <cf.UInt8>byte2, <cf.UInt8>byte3,
                                                      <cf.UInt8>byte4, <cf.UInt8>byte5, <cf.UInt8>byte6)
    return (msg.word0, msg.word1)

# MIDI 2.0 Channel Voice Message Functions

def midi2_channel_voice_message(int group, int status, int channel, int index, long value):
    """Create a MIDI 2.0 Channel Voice message.

    Args:
        group: MIDI group (0-15)
        status: MIDI status nibble
        channel: MIDI channel (0-15)
        index: 16-bit index value
        value: 32-bit data value

    Returns:
        Tuple of (word0, word1) for 64-bit MIDI message
    """
    cdef cm.MIDIMessage_64 msg = cm.MIDI2ChannelVoiceMessage(<cf.UInt8>group, <cf.UInt8>status,
                                                                  <cf.UInt8>channel, <ca.UInt16>index, <cf.UInt32>value)
    return (msg.word0, msg.word1)

def midi2_note_on(int group, int channel, int note_number, int attribute_type, int attribute_data, int velocity):
    """Create a MIDI 2.0 Note On message.

    Args:
        group: MIDI group (0-15)
        channel: MIDI channel (0-15)
        note_number: Note number (0-127)
        attribute_type: Note attribute type
        attribute_data: Note attribute data (16-bit)
        velocity: Note velocity (16-bit)

    Returns:
        Tuple of (word0, word1) for 64-bit MIDI message
    """
    cdef cm.MIDIMessage_64 msg = cm.MIDI2NoteOn(<cf.UInt8>group, <cf.UInt8>channel, <cf.UInt8>note_number,
                                                     <cf.UInt8>attribute_type, <ca.UInt16>attribute_data, <ca.UInt16>velocity)
    return (msg.word0, msg.word1)

def midi2_note_off(int group, int channel, int note_number, int attribute_type, int attribute_data, int velocity):
    """Create a MIDI 2.0 Note Off message.

    Args:
        group: MIDI group (0-15)
        channel: MIDI channel (0-15)
        note_number: Note number (0-127)
        attribute_type: Note attribute type
        attribute_data: Note attribute data (16-bit)
        velocity: Note velocity (16-bit)

    Returns:
        Tuple of (word0, word1) for 64-bit MIDI message
    """
    cdef cm.MIDIMessage_64 msg = cm.MIDI2NoteOff(<cf.UInt8>group, <cf.UInt8>channel, <cf.UInt8>note_number,
                                                      <cf.UInt8>attribute_type, <ca.UInt16>attribute_data, <ca.UInt16>velocity)
    return (msg.word0, msg.word1)

def midi2_control_change(int group, int channel, int index, long value):
    """Create a MIDI 2.0 Control Change message.

    Args:
        group: MIDI group (0-15)
        channel: MIDI channel (0-15)
        index: Controller number
        value: Controller value (32-bit)

    Returns:
        Tuple of (word0, word1) for 64-bit MIDI message
    """
    cdef cm.MIDIMessage_64 msg = cm.MIDI2ControlChange(<cf.UInt8>group, <cf.UInt8>channel,
                                                            <cf.UInt8>index, <cf.UInt32>value)
    return (msg.word0, msg.word1)

def midi2_program_change(int group, int channel, bint bank_is_valid, int program, int bank_msb, int bank_lsb):
    """Create a MIDI 2.0 Program Change message.

    Args:
        group: MIDI group (0-15)
        channel: MIDI channel (0-15)
        bank_is_valid: Whether bank change is included
        program: Program number
        bank_msb: Bank MSB
        bank_lsb: Bank LSB

    Returns:
        Tuple of (word0, word1) for 64-bit MIDI message
    """
    cdef cm.MIDIMessage_64 msg = cm.MIDI2ProgramChange(<cf.UInt8>group, <cf.UInt8>channel, bank_is_valid,
                                                            <cf.UInt8>program, <cf.UInt8>bank_msb, <cf.UInt8>bank_lsb)
    return (msg.word0, msg.word1)

def midi2_pitch_bend(int group, int channel, long value):
    """Create a MIDI 2.0 Pitch Bend message.

    Args:
        group: MIDI group (0-15)
        channel: MIDI channel (0-15)
        value: Pitch bend value (32-bit)

    Returns:
        Tuple of (word0, word1) for 64-bit MIDI message
    """
    cdef cm.MIDIMessage_64 msg = cm.MIDI2PitchBend(<cf.UInt8>group, <cf.UInt8>channel, <cf.UInt32>value)
    return (msg.word0, msg.word1)

# MIDI Message Type Constants

def get_midi_message_type_utility():
    """Get the Utility message type constant."""
    return cm.kMIDIMessageTypeUtility

def get_midi_message_type_system():
    """Get the System message type constant."""
    return cm.kMIDIMessageTypeSystem

def get_midi_message_type_channel_voice1():
    """Get the Channel Voice 1 (MIDI 1.0) message type constant."""
    return cm.kMIDIMessageTypeChannelVoice1

def get_midi_message_type_sysex():
    """Get the SysEx message type constant."""
    return cm.kMIDIMessageTypeSysEx

def get_midi_message_type_channel_voice2():
    """Get the Channel Voice 2 (MIDI 2.0) message type constant."""
    return cm.kMIDIMessageTypeChannelVoice2

def get_midi_message_type_data128():
    """Get the Data128 message type constant."""
    return cm.kMIDIMessageTypeData128

# MIDI CV Status Constants

def get_midi_cv_status_note_off():
    """Get the Note Off status constant."""
    return cm.kMIDICVStatusNoteOff

def get_midi_cv_status_note_on():
    """Get the Note On status constant."""
    return cm.kMIDICVStatusNoteOn

def get_midi_cv_status_poly_pressure():
    """Get the Poly Pressure status constant."""
    return cm.kMIDICVStatusPolyPressure

def get_midi_cv_status_control_change():
    """Get the Control Change status constant."""
    return cm.kMIDICVStatusControlChange

def get_midi_cv_status_program_change():
    """Get the Program Change status constant."""
    return cm.kMIDICVStatusProgramChange

def get_midi_cv_status_channel_pressure():
    """Get the Channel Pressure status constant."""
    return cm.kMIDICVStatusChannelPressure

def get_midi_cv_status_pitch_bend():
    """Get the Pitch Bend status constant."""
    return cm.kMIDICVStatusPitchBend


# MIDI Setup (Device and Entity Management) Functions

def midi_device_new_entity(long device, str name, int protocol, bint embedded, int num_source_endpoints, int num_destination_endpoints):
    """Create a new entity for a MIDI device (macOS 11.0+, iOS 14.0+).

    Args:
        device: The MIDIDeviceRef to add an entity to
        name: Name of the new entity
        protocol: MIDI protocol ID (1 for MIDI 1.0, 2 for MIDI 2.0)
        embedded: True if entity is inside device, False if external connectors
        num_source_endpoints: Number of source endpoints for the entity
        num_destination_endpoints: Number of destination endpoints for the entity

    Returns:
        The new MIDIEntityRef

    Raises:
        RuntimeError: If entity creation fails
    """
    cdef cm.MIDIEntityRef entity
    cdef cf.CFStringRef cf_name = str_to_cfstring(name)

    cdef cf.OSStatus status
    try:
        status = cm.MIDIDeviceNewEntity(
            <cm.MIDIDeviceRef>device,
            cf_name,
            <cm.MIDIProtocolID>protocol,
            <cf.Boolean>embedded,
            <cm.ItemCount>num_source_endpoints,
            <cm.ItemCount>num_destination_endpoints,
            &entity
        )

        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "MIDIDeviceNewEntity"))

        return entity

    finally:
        if cf_name:
            cf.CFRelease(cf_name)

def midi_device_add_entity(long device, str name, bint embedded, int num_source_endpoints, int num_destination_endpoints):
    """Add an entity to a MIDI device (deprecated, use midi_device_new_entity).

    Args:
        device: The MIDIDeviceRef to add an entity to
        name: Name of the new entity
        embedded: True if entity is inside device, False if external connectors
        num_source_endpoints: Number of source endpoints for the entity
        num_destination_endpoints: Number of destination endpoints for the entity

    Returns:
        The new MIDIEntityRef

    Raises:
        RuntimeError: If entity creation fails
    """
    cdef cm.MIDIEntityRef entity
    cdef cf.CFStringRef cf_name = str_to_cfstring(name)

    cdef cf.OSStatus status
    try:
        status = cm.MIDIDeviceAddEntity(
            <cm.MIDIDeviceRef>device,
            cf_name,
            <cf.Boolean>embedded,
            <cm.ItemCount>num_source_endpoints,
            <cm.ItemCount>num_destination_endpoints,
            &entity
        )

        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "MIDIDeviceAddEntity"))

        return entity

    finally:
        if cf_name:
            cf.CFRelease(cf_name)

def midi_device_remove_entity(long device, long entity):
    """Remove an entity from a MIDI device.

    Args:
        device: The MIDIDeviceRef to remove entity from
        entity: The MIDIEntityRef to remove

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If entity removal fails
    """
    cdef cf.OSStatus status = cm.MIDIDeviceRemoveEntity(
        <cm.MIDIDeviceRef>device,
        <cm.MIDIEntityRef>entity
    )

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MIDIDeviceRemoveEntity"))

    return status

def midi_entity_add_or_remove_endpoints(long entity, int num_source_endpoints, int num_destination_endpoints):
    """Add or remove endpoints from a MIDI entity.

    Args:
        entity: The MIDIEntityRef to modify
        num_source_endpoints: Desired number of source endpoints
        num_destination_endpoints: Desired number of destination endpoints

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If endpoint modification fails
    """
    cdef cf.OSStatus status = cm.MIDIEntityAddOrRemoveEndpoints(
        <cm.MIDIEntityRef>entity,
        <cm.ItemCount>num_source_endpoints,
        <cm.ItemCount>num_destination_endpoints
    )

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MIDIEntityAddOrRemoveEndpoints"))

    return status

def midi_setup_add_device(long device):
    """Add a driver-owned MIDI device to the current setup.

    Args:
        device: The MIDIDeviceRef to add

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If device addition fails
    """
    cdef cf.OSStatus status = cm.MIDISetupAddDevice(<cm.MIDIDeviceRef>device)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MIDISetupAddDevice"))

    return status

def midi_setup_remove_device(long device):
    """Remove a driver-owned MIDI device from the current setup.

    Args:
        device: The MIDIDeviceRef to remove

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If device removal fails
    """
    cdef cf.OSStatus status = cm.MIDISetupRemoveDevice(<cm.MIDIDeviceRef>device)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MIDISetupRemoveDevice"))

    return status

def midi_setup_add_external_device(long device):
    """Add an external MIDI device to the current setup.

    Args:
        device: The MIDIDeviceRef to add

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If external device addition fails
    """
    cdef cf.OSStatus status = cm.MIDISetupAddExternalDevice(<cm.MIDIDeviceRef>device)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MIDISetupAddExternalDevice"))

    return status

def midi_setup_remove_external_device(long device):
    """Remove an external MIDI device from the current setup.

    Args:
        device: The MIDIDeviceRef to remove

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If external device removal fails
    """
    cdef cf.OSStatus status = cm.MIDISetupRemoveExternalDevice(<cm.MIDIDeviceRef>device)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MIDISetupRemoveExternalDevice"))

    return status

def midi_external_device_create(str name, str manufacturer, str model):
    """Create a new external MIDI device.

    Args:
        name: Name of the device
        manufacturer: Manufacturer name
        model: Model name

    Returns:
        The new MIDIDeviceRef

    Raises:
        RuntimeError: If device creation fails
    """
    cdef cm.MIDIDeviceRef device
    cdef cf.CFStringRef cf_name, cf_manufacturer, cf_model
    cdef bytes name_bytes = name.encode('utf-8')
    cdef bytes manufacturer_bytes = manufacturer.encode('utf-8')
    cdef bytes model_bytes = model.encode('utf-8')

    cf_name = cf.CFStringCreateWithCString(
        cf.kCFAllocatorDefault, name_bytes, cf.kCFStringEncodingUTF8
    )
    cf_manufacturer = cf.CFStringCreateWithCString(
        cf.kCFAllocatorDefault, manufacturer_bytes, cf.kCFStringEncodingUTF8
    )
    cf_model = cf.CFStringCreateWithCString(
        cf.kCFAllocatorDefault, model_bytes, cf.kCFStringEncodingUTF8
    )

    cdef cf.OSStatus status
    try:
        status = cm.MIDIExternalDeviceCreate(
            cf_name, cf_manufacturer, cf_model, &device
        )

        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "MIDIExternalDeviceCreate"))

        return device

    finally:
        if cf_name:
            cf.CFRelease(cf_name)
        if cf_manufacturer:
            cf.CFRelease(cf_manufacturer)
        if cf_model:
            cf.CFRelease(cf_model)


# MIDI Driver Functions

def midi_device_create(str name, str manufacturer, str model):
    """Create a new MIDI device (available to non-drivers).

    Args:
        name: Name of the device
        manufacturer: Manufacturer name
        model: Model name

    Returns:
        The new MIDIDeviceRef

    Raises:
        RuntimeError: If device creation fails
    """
    cdef cm.MIDIDeviceRef device
    cdef cf.CFStringRef cf_name, cf_manufacturer, cf_model
    cdef bytes name_bytes = name.encode('utf-8')
    cdef bytes manufacturer_bytes = manufacturer.encode('utf-8')
    cdef bytes model_bytes = model.encode('utf-8')

    cf_name = cf.CFStringCreateWithCString(
        cf.kCFAllocatorDefault, name_bytes, cf.kCFStringEncodingUTF8
    )
    cf_manufacturer = cf.CFStringCreateWithCString(
        cf.kCFAllocatorDefault, manufacturer_bytes, cf.kCFStringEncodingUTF8
    )
    cf_model = cf.CFStringCreateWithCString(
        cf.kCFAllocatorDefault, model_bytes, cf.kCFStringEncodingUTF8
    )

    cdef cf.OSStatus status
    try:
        # NULL owner indicates non-driver creation
        status = cm.MIDIDeviceCreate(
            <cm.MIDIDriverRef>NULL,
            cf_name, cf_manufacturer, cf_model, &device
        )

        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "MIDIDeviceCreate"))

        return device

    finally:
        if cf_name:
            cf.CFRelease(cf_name)
        if cf_manufacturer:
            cf.CFRelease(cf_manufacturer)
        if cf_model:
            cf.CFRelease(cf_model)

def midi_device_dispose(long device):
    """Dispose a MIDI device that hasn't been added to the system.

    Args:
        device: The MIDIDeviceRef to dispose

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If device disposal fails
    """
    cdef cf.OSStatus status = cm.MIDIDeviceDispose(<cm.MIDIDeviceRef>device)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MIDIDeviceDispose"))

    return status

def midi_device_list_get_number_of_devices(long dev_list):
    """Get the number of devices in a device list.

    Args:
        dev_list: The MIDIDeviceListRef

    Returns:
        Number of devices in the list
    """
    return cm.MIDIDeviceListGetNumberOfDevices(<cm.MIDIDeviceListRef>dev_list)

def midi_device_list_get_device(long dev_list, int index):
    """Get a device from a device list.

    Args:
        dev_list: The MIDIDeviceListRef
        index: Index of the device to retrieve (0-based)

    Returns:
        The MIDIDeviceRef at the specified index

    Raises:
        IndexError: If index is out of bounds
    """
    cdef cm.ItemCount num_devices = cm.MIDIDeviceListGetNumberOfDevices(<cm.MIDIDeviceListRef>dev_list)

    if index < 0 or <cm.ItemCount>index >= num_devices:
        raise IndexError(f"Device index {index} out of bounds (0-{num_devices-1})")

    cdef cm.MIDIDeviceRef device = cm.MIDIDeviceListGetDevice(
        <cm.MIDIDeviceListRef>dev_list, <cm.ItemCount>index
    )

    if device == 0:
        raise RuntimeError(f"Failed to get device at index {index}")

    return device

def midi_device_list_add_device(long dev_list, long device):
    """Add a device to a device list.

    Args:
        dev_list: The MIDIDeviceListRef
        device: The MIDIDeviceRef to add

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If adding device fails
    """
    cdef cf.OSStatus status = cm.MIDIDeviceListAddDevice(
        <cm.MIDIDeviceListRef>dev_list, <cm.MIDIDeviceRef>device
    )

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MIDIDeviceListAddDevice"))

    return status

def midi_device_list_dispose(long dev_list):
    """Dispose a device list (but not the contained devices).

    Args:
        dev_list: The MIDIDeviceListRef to dispose

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If disposal fails
    """
    cdef cf.OSStatus status = cm.MIDIDeviceListDispose(<cm.MIDIDeviceListRef>dev_list)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MIDIDeviceListDispose"))

    return status

def midi_endpoint_set_ref_cons(long endpoint, long ref1=0, long ref2=0):
    """Set reference constants for a MIDI endpoint.

    Args:
        endpoint: The MIDIEndpointRef
        ref1: First reference constant (optional)
        ref2: Second reference constant (optional)

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If setting refCons fails
    """
    cdef cf.OSStatus status = cm.MIDIEndpointSetRefCons(
        <cm.MIDIEndpointRef>endpoint,
        <void*>ref1,
        <void*>ref2
    )

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MIDIEndpointSetRefCons"))

    return status

def midi_endpoint_get_ref_cons(long endpoint):
    """Get reference constants for a MIDI endpoint.

    Args:
        endpoint: The MIDIEndpointRef

    Returns:
        Tuple of (ref1, ref2) as integers

    Raises:
        RuntimeError: If getting refCons fails
    """
    cdef void* ref1
    cdef void* ref2
    cdef cf.OSStatus status = cm.MIDIEndpointGetRefCons(
        <cm.MIDIEndpointRef>endpoint, &ref1, &ref2
    )

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MIDIEndpointGetRefCons"))

    return (<long>ref1, <long>ref2)

def midi_get_driver_io_runloop():
    """Get the driver I/O run loop.

    Returns:
        CFRunLoopRef as an integer (for advanced use)

    Note:
        This is primarily used by MIDI drivers for high-priority I/O operations.
    """
    cdef ca.CFRunLoopRef runloop = cm.MIDIGetDriverIORunLoop()
    return <long>runloop

def midi_get_driver_device_list(long driver):
    """Get the device list for a specific driver.

    Args:
        driver: The MIDIDriverRef

    Returns:
        MIDIDeviceListRef containing devices owned by the driver

    Note:
        The returned device list should be disposed using midi_device_list_dispose().
        This function is primarily useful for driver development.
    """
    cdef cm.MIDIDeviceListRef dev_list = cm.MIDIGetDriverDeviceList(<cm.MIDIDriverRef>driver)
    return dev_list

def midi_driver_enable_monitoring(long driver, bint enabled):
    """Enable or disable MIDI monitoring for a driver.

    Args:
        driver: The MIDIDriverRef
        enabled: True to enable monitoring, False to disable

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If enabling/disabling monitoring fails

    Note:
        This allows a driver to monitor all outgoing MIDI packets in the system.
        Primarily used for specialized drivers like MIDI monitor displays.
    """
    cdef cf.OSStatus status = cm.MIDIDriverEnableMonitoring(
        <cm.MIDIDriverRef>driver, <cf.Boolean>enabled
    )

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MIDIDriverEnableMonitoring"))

    return status


# MIDI Thru Connection Functions

def midi_thru_connection_params_initialize():
    """Initialize a MIDIThruConnectionParams structure with default values.

    Returns:
        Dictionary containing the default thru connection parameters

    Note:
        This creates a basic structure with no endpoints and no transformations.
        You can then modify the returned dictionary and use it with other functions.
    """
    cdef cm.MIDIThruConnectionParams params
    cm.MIDIThruConnectionParamsInitialize(&params)

    # Convert to Python dictionary for easier manipulation
    result = {
        'version': params.version,
        'sources': [],
        'destinations': [],
        'channelMap': [params.channelMap[i] for i in range(16)],
        'lowVelocity': params.lowVelocity,
        'highVelocity': params.highVelocity,
        'lowNote': params.lowNote,
        'highNote': params.highNote,
        'noteNumber': {'transform': params.noteNumber.transform, 'param': params.noteNumber.param},
        'velocity': {'transform': params.velocity.transform, 'param': params.velocity.param},
        'keyPressure': {'transform': params.keyPressure.transform, 'param': params.keyPressure.param},
        'channelPressure': {'transform': params.channelPressure.transform, 'param': params.channelPressure.param},
        'programChange': {'transform': params.programChange.transform, 'param': params.programChange.param},
        'pitchBend': {'transform': params.pitchBend.transform, 'param': params.pitchBend.param},
        'filterOutSysEx': params.filterOutSysEx,
        'filterOutMTC': params.filterOutMTC,
        'filterOutBeatClock': params.filterOutBeatClock,
        'filterOutTuneRequest': params.filterOutTuneRequest,
        'filterOutAllControls': params.filterOutAllControls,
        'controlTransforms': [],
        'valueMaps': []
    }

    return result

def midi_thru_connection_create(str persistent_owner_id=None, dict connection_params=None):
    """Create a MIDI thru connection.

    Args:
        persistent_owner_id: If provided, connection persists; if None, owned by client
        connection_params: Dictionary with connection parameters (use midi_thru_connection_params_initialize())

    Returns:
        MIDIThruConnectionRef

    Raises:
        RuntimeError: If connection creation fails
    """
    if connection_params is None:
        connection_params = midi_thru_connection_params_initialize()

    # Convert Python dict back to C structure
    cdef cm.MIDIThruConnectionParams params
    cdef int note_transform
    cdef int velocity_transform
    cm.MIDIThruConnectionParamsInitialize(&params)

    # Fill in the structure from the dictionary
    params.version = connection_params.get('version', 0)

    # Sources
    sources = connection_params.get('sources', [])
    params.numSources = min(len(sources), 8)
    for i in range(params.numSources):
        if isinstance(sources[i], dict):
            params.sources[i].endpointRef = <cm.MIDIEndpointRef>sources[i].get('endpointRef', 0)
            params.sources[i].uniqueID = <cm.MIDIUniqueID>sources[i].get('uniqueID', 0)

    # Destinations
    destinations = connection_params.get('destinations', [])
    params.numDestinations = min(len(destinations), 8)
    for i in range(params.numDestinations):
        if isinstance(destinations[i], dict):
            params.destinations[i].endpointRef = <cm.MIDIEndpointRef>destinations[i].get('endpointRef', 0)
            params.destinations[i].uniqueID = <cm.MIDIUniqueID>destinations[i].get('uniqueID', 0)

    # Channel map
    channel_map = connection_params.get('channelMap', list(range(16)))
    for i in range(16):
        params.channelMap[i] = <cf.UInt8>channel_map[i] if i < len(channel_map) else <cf.UInt8>i

    # Velocity and note filtering
    params.lowVelocity = <cf.UInt8>connection_params.get('lowVelocity', 0)
    params.highVelocity = <cf.UInt8>connection_params.get('highVelocity', 0)
    params.lowNote = <cf.UInt8>connection_params.get('lowNote', 0)
    params.highNote = <cf.UInt8>connection_params.get('highNote', 127)

    # Transform settings
    note_number = connection_params.get('noteNumber', {'transform': 0, 'param': 0})
    note_transform = note_number.get('transform', 0)
    params.noteNumber.transform = <cm.MIDITransformType>note_transform
    params.noteNumber.param = <ca.SInt16>note_number.get('param', 0)

    velocity = connection_params.get('velocity', {'transform': 0, 'param': 0})
    velocity_transform = velocity.get('transform', 0)
    params.velocity.transform = <cm.MIDITransformType>velocity_transform
    params.velocity.param = <ca.SInt16>velocity.get('param', 0)

    # Filter settings
    params.filterOutSysEx = <cf.UInt8>connection_params.get('filterOutSysEx', 0)
    params.filterOutMTC = <cf.UInt8>connection_params.get('filterOutMTC', 0)
    params.filterOutBeatClock = <cf.UInt8>connection_params.get('filterOutBeatClock', 0)
    params.filterOutTuneRequest = <cf.UInt8>connection_params.get('filterOutTuneRequest', 0)
    params.filterOutAllControls = <cf.UInt8>connection_params.get('filterOutAllControls', 0)

    # Note: For simplicity, we're not implementing the variable-length portions
    # (control transforms and value maps) in this basic wrapper
    params.numControlTransforms = 0
    params.numMaps = 0

    # Create CFData from the structure
    cdef cf.CFDataRef cf_params = ca.CFDataCreate(
        cf.kCFAllocatorDefault,
        <cf.UInt8*>&params,
        sizeof(cm.MIDIThruConnectionParams)
    )

    cdef cf.CFStringRef cf_owner_id = NULL
    cdef bytes owner_id_bytes
    if persistent_owner_id is not None:
        owner_id_bytes = persistent_owner_id.encode('utf-8')
        cf_owner_id = cf.CFStringCreateWithCString(
            cf.kCFAllocatorDefault, owner_id_bytes, cf.kCFStringEncodingUTF8
        )

    cdef cm.MIDIThruConnectionRef connection
    cdef cf.OSStatus status

    try:
        status = cm.MIDIThruConnectionCreate(cf_owner_id, cf_params, &connection)

        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "MIDIThruConnectionCreate"))

        return connection

    finally:
        if cf_params:
            cf.CFRelease(cf_params)
        if cf_owner_id:
            cf.CFRelease(cf_owner_id)

def midi_thru_connection_dispose(long connection):
    """Dispose a MIDI thru connection.

    Args:
        connection: The MIDIThruConnectionRef to dispose

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If disposal fails
    """
    cdef cf.OSStatus status = cm.MIDIThruConnectionDispose(<cm.MIDIThruConnectionRef>connection)

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MIDIThruConnectionDispose"))

    return status

def midi_thru_connection_get_params(long connection):
    """Get the parameters of a MIDI thru connection.

    Args:
        connection: The MIDIThruConnectionRef

    Returns:
        Dictionary containing the connection parameters

    Raises:
        RuntimeError: If getting parameters fails
    """
    cdef cf.CFDataRef cf_params
    cdef cf.OSStatus status = cm.MIDIThruConnectionGetParams(
        <cm.MIDIThruConnectionRef>connection, &cf_params
    )

    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "MIDIThruConnectionGetParams"))

    cdef cf.CFIndex data_length
    cdef cf.UInt8* data_ptr
    cdef cm.MIDIThruConnectionParams* params

    try:
        # Extract the data
        data_length = ca.CFDataGetLength(cf_params)
        data_ptr = <cf.UInt8*>ca.CFDataGetBytePtr(cf_params)

        if data_length < <cf.CFIndex>sizeof(cm.MIDIThruConnectionParams):
            raise RuntimeError("Invalid connection parameters data")

        params = <cm.MIDIThruConnectionParams*>data_ptr

        # Convert to Python dictionary
        result = {
            'version': params.version,
            'sources': [],
            'destinations': [],
            'channelMap': [params.channelMap[i] for i in range(16)],
            'lowVelocity': params.lowVelocity,
            'highVelocity': params.highVelocity,
            'lowNote': params.lowNote,
            'highNote': params.highNote,
            'noteNumber': {'transform': params.noteNumber.transform, 'param': params.noteNumber.param},
            'velocity': {'transform': params.velocity.transform, 'param': params.velocity.param},
            'keyPressure': {'transform': params.keyPressure.transform, 'param': params.keyPressure.param},
            'channelPressure': {'transform': params.channelPressure.transform, 'param': params.channelPressure.param},
            'programChange': {'transform': params.programChange.transform, 'param': params.programChange.param},
            'pitchBend': {'transform': params.pitchBend.transform, 'param': params.pitchBend.param},
            'filterOutSysEx': params.filterOutSysEx,
            'filterOutMTC': params.filterOutMTC,
            'filterOutBeatClock': params.filterOutBeatClock,
            'filterOutTuneRequest': params.filterOutTuneRequest,
            'filterOutAllControls': params.filterOutAllControls,
            'numControlTransforms': params.numControlTransforms,
            'numMaps': params.numMaps
        }

        # Add sources
        for i in range(params.numSources):
            source = {
                'endpointRef': params.sources[i].endpointRef,
                'uniqueID': params.sources[i].uniqueID
            }
            result['sources'].append(source)

        # Add destinations
        for i in range(params.numDestinations):
            dest = {
                'endpointRef': params.destinations[i].endpointRef,
                'uniqueID': params.destinations[i].uniqueID
            }
            result['destinations'].append(dest)

        return result

    finally:
        if cf_params:
            cf.CFRelease(cf_params)

def midi_thru_connection_set_params(long connection, dict connection_params):
    """Set the parameters of a MIDI thru connection.

    Args:
        connection: The MIDIThruConnectionRef
        connection_params: Dictionary with new connection parameters

    Returns:
        OSStatus result code (0 on success)

    Raises:
        RuntimeError: If setting parameters fails
    """
    # Convert Python dict to C structure (similar to create function)
    cdef cm.MIDIThruConnectionParams params
    cm.MIDIThruConnectionParamsInitialize(&params)

    # Fill in the structure from the dictionary (abbreviated version)
    params.version = connection_params.get('version', 0)

    # Sources
    sources = connection_params.get('sources', [])
    params.numSources = min(len(sources), 8)
    for i in range(params.numSources):
        if isinstance(sources[i], dict):
            params.sources[i].endpointRef = <cm.MIDIEndpointRef>sources[i].get('endpointRef', 0)
            params.sources[i].uniqueID = <cm.MIDIUniqueID>sources[i].get('uniqueID', 0)

    # Destinations
    destinations = connection_params.get('destinations', [])
    params.numDestinations = min(len(destinations), 8)
    for i in range(params.numDestinations):
        if isinstance(destinations[i], dict):
            params.destinations[i].endpointRef = <cm.MIDIEndpointRef>destinations[i].get('endpointRef', 0)
            params.destinations[i].uniqueID = <cm.MIDIUniqueID>destinations[i].get('uniqueID', 0)

    # Basic parameters
    params.filterOutSysEx = <cf.UInt8>connection_params.get('filterOutSysEx', 0)
    params.filterOutMTC = <cf.UInt8>connection_params.get('filterOutMTC', 0)
    params.filterOutBeatClock = <cf.UInt8>connection_params.get('filterOutBeatClock', 0)
    params.filterOutAllControls = <cf.UInt8>connection_params.get('filterOutAllControls', 0)

    # Create CFData from the structure
    cdef cf.CFDataRef cf_params = ca.CFDataCreate(
        cf.kCFAllocatorDefault,
        <cf.UInt8*>&params,
        sizeof(cm.MIDIThruConnectionParams)
    )

    cdef cf.OSStatus status
    try:
        status = cm.MIDIThruConnectionSetParams(
            <cm.MIDIThruConnectionRef>connection, cf_params
        )

        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "MIDIThruConnectionSetParams"))

        return status

    finally:
        if cf_params:
            cf.CFRelease(cf_params)

def midi_thru_connection_find(str persistent_owner_id):
    """Find all thru connections created by a specific owner.

    Args:
        persistent_owner_id: The ID of the owner whose connections to find

    Returns:
        List of MIDIThruConnectionRef values

    Raises:
        RuntimeError: If finding connections fails
    """
    cdef bytes owner_id_bytes = persistent_owner_id.encode('utf-8')
    cdef cf.CFStringRef cf_owner_id = cf.CFStringCreateWithCString(
        cf.kCFAllocatorDefault, owner_id_bytes, cf.kCFStringEncodingUTF8
    )

    cdef cf.CFDataRef cf_connection_list
    cdef cf.OSStatus status
    cdef cf.CFIndex data_length
    cdef cf.UInt8* data_ptr
    cdef cf.CFIndex num_connections
    cdef cm.MIDIThruConnectionRef* connections

    try:
        status = cm.MIDIThruConnectionFind(cf_owner_id, &cf_connection_list)

        if status != 0:
            raise RuntimeError(format_osstatus_error(status, "MIDIThruConnectionFind"))

        # Extract the connection list
        data_length = ca.CFDataGetLength(cf_connection_list)
        data_ptr = <cf.UInt8*>ca.CFDataGetBytePtr(cf_connection_list)

        # Each connection is a MIDIThruConnectionRef (which is a MIDIObjectRef)
        num_connections = data_length // sizeof(cm.MIDIThruConnectionRef)
        connections = <cm.MIDIThruConnectionRef*>data_ptr

        result = []
        for i in range(num_connections):
            result.append(connections[i])

        return result

    finally:
        if cf_owner_id:
            cf.CFRelease(cf_owner_id)
        if cf_connection_list:
            cf.CFRelease(cf_connection_list)

# MIDI Thru Connection Constants

def get_midi_transform_none():
    """Get the 'None' transform type constant."""
    return cm.kMIDITransform_None

def get_midi_transform_filter_out():
    """Get the 'FilterOut' transform type constant."""
    return cm.kMIDITransform_FilterOut

def get_midi_transform_map_control():
    """Get the 'MapControl' transform type constant."""
    return cm.kMIDITransform_MapControl

def get_midi_transform_add():
    """Get the 'Add' transform type constant."""
    return cm.kMIDITransform_Add

def get_midi_transform_scale():
    """Get the 'Scale' transform type constant."""
    return cm.kMIDITransform_Scale

def get_midi_transform_min_value():
    """Get the 'MinValue' transform type constant."""
    return cm.kMIDITransform_MinValue

def get_midi_transform_max_value():
    """Get the 'MaxValue' transform type constant."""
    return cm.kMIDITransform_MaxValue

def get_midi_transform_map_value():
    """Get the 'MapValue' transform type constant."""
    return cm.kMIDITransform_MapValue

def get_midi_control_type_7bit():
    """Get the '7Bit' control type constant."""
    return cm.kMIDIControlType_7Bit

def get_midi_control_type_14bit():
    """Get the '14Bit' control type constant."""
    return cm.kMIDIControlType_14Bit

def get_midi_control_type_7bit_rpn():
    """Get the '7BitRPN' control type constant."""
    return cm.kMIDIControlType_7BitRPN

def get_midi_control_type_14bit_rpn():
    """Get the '14BitRPN' control type constant."""
    return cm.kMIDIControlType_14BitRPN

def get_midi_control_type_7bit_nrpn():
    """Get the '7BitNRPN' control type constant."""
    return cm.kMIDIControlType_7BitNRPN

def get_midi_control_type_14bit_nrpn():
    """Get the '14BitNRPN' control type constant."""
    return cm.kMIDIControlType_14BitNRPN

def get_midi_thru_connection_max_endpoints():
    """Get the maximum number of endpoints for a thru connection."""
    return 8  # kMIDIThruConnection_MaxEndpoints


# ============================================================================
# Cython Extension Classes
# ============================================================================

# Cython extension class for automatic resource management in coremusic.

# The CoreAudioObject base class has automatic resource cleanup via __dealloc__.
# All other classes are implemented as pure Python classes in the objects module.

cdef class CoreAudioObject:
    """Base class for all CoreAudio objects with automatic resource management

    This is the only Cython extension class. All other classes are implemented
    as pure Python classes deriving from it.

    Resource release happens in ``__del__`` rather than ``__dealloc__``.
    ``__dealloc__`` can only reach the ``cdef`` ``_dispose_internal``, which a
    Python subclass cannot override, so subclass cleanup written as a
    ``dispose()`` override was never reached at collection time and every
    CoreAudio handle leaked unless the caller used ``with`` or ``close()``.
    ``__del__`` maps to ``tp_finalize``, which runs before deallocation and
    does normal method lookup, so the subclass override is found.

    Explicit cleanup via ``with`` or ``close()`` is still preferred: audio
    hardware should be released at a predictable point, not whenever the
    collector happens to run.
    """

    cdef long _object_id
    cdef bint _is_disposed

    def __cinit__(self):
        self._object_id = 0
        self._is_disposed = False

    def __del__(self):
        """Release the underlying resource when the object is finalized.

        Dispatches to ``dispose()`` so subclass overrides run. Finalizers must
        not raise, and this one can run during interpreter shutdown when module
        globals are already torn down, so every failure is swallowed -- an
        undisposed handle is preferable to an error at an arbitrary point in an
        unrelated thread.
        """
        try:
            if not self._is_disposed:
                self.dispose()
        except Exception:
            pass

    def __dealloc__(self):
        """Final backstop; __del__ has normally already released the resource."""
        if not self._is_disposed:
            self._dispose_internal()

    @property
    def is_disposed(self) -> bool:
        """Check if the object has been disposed"""
        return self._is_disposed

    def dispose(self) -> None:
        """Explicitly dispose of the object's resources"""
        if not self._is_disposed:
            self._dispose_internal()

    cdef void _dispose_internal(self):
        """Internal disposal implementation"""
        self._is_disposed = True
        self._object_id = 0

    def _ensure_not_disposed(self) -> None:
        """Ensure the object has not been disposed"""
        if self._is_disposed:
            raise RuntimeError(f"{self.__class__.__name__} has been disposed")

    @property
    def object_id(self) -> int:
        """Expose object ID for testing purposes"""
        return self._object_id

    def _set_object_id(self, object_id: int) -> None:
        """Set object ID (for internal use)"""
        self._object_id = object_id


# ============================================================================
# AUGraph API
# ============================================================================

def au_graph_new() -> int:
    """Create a new AUGraph

    Returns:
        AUGraph ID

    Raises:
        RuntimeError: If graph creation fails
    """
    cdef at.AUGraph graph
    cdef cf.OSStatus status

    status = at.NewAUGraph(&graph)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "NewAUGraph"))

    return <long>graph


def au_graph_dispose(long graph_id):
    """Dispose an AUGraph

    Args:
        graph_id: AUGraph ID

    Raises:
        RuntimeError: If disposal fails
    """
    cdef cf.OSStatus status = at.DisposeAUGraph(<at.AUGraph>graph_id)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "DisposeAUGraph"))


def au_graph_open(long graph_id):
    """Open an AUGraph (opens AudioUnits but doesn't initialize)

    Args:
        graph_id: AUGraph ID

    Raises:
        RuntimeError: If open fails
    """
    cdef cf.OSStatus status = at.AUGraphOpen(<at.AUGraph>graph_id)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AUGraphOpen"))


def au_graph_close(long graph_id):
    """Close an AUGraph

    Args:
        graph_id: AUGraph ID

    Raises:
        RuntimeError: If close fails
    """
    cdef cf.OSStatus status = at.AUGraphClose(<at.AUGraph>graph_id)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AUGraphClose"))


def au_graph_initialize(long graph_id):
    """Initialize an AUGraph (prepares for rendering)

    Args:
        graph_id: AUGraph ID

    Raises:
        RuntimeError: If initialization fails
    """
    cdef cf.OSStatus status = at.AUGraphInitialize(<at.AUGraph>graph_id)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AUGraphInitialize"))


def au_graph_uninitialize(long graph_id):
    """Uninitialize an AUGraph

    Args:
        graph_id: AUGraph ID

    Raises:
        RuntimeError: If uninitialization fails
    """
    cdef cf.OSStatus status = at.AUGraphUninitialize(<at.AUGraph>graph_id)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AUGraphUninitialize"))


def au_graph_start(long graph_id):
    """Start an AUGraph (begins rendering)

    Args:
        graph_id: AUGraph ID

    Raises:
        RuntimeError: If start fails
    """
    cdef cf.OSStatus status = at.AUGraphStart(<at.AUGraph>graph_id)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AUGraphStart"))


def au_graph_stop(long graph_id):
    """Stop an AUGraph (stops rendering)

    Args:
        graph_id: AUGraph ID

    Raises:
        RuntimeError: If stop fails
    """
    cdef cf.OSStatus status = at.AUGraphStop(<at.AUGraph>graph_id)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AUGraphStop"))


def au_graph_is_open(long graph_id) -> bool:
    """Check if AUGraph is open

    Args:
        graph_id: AUGraph ID

    Returns:
        True if open, False otherwise

    Raises:
        RuntimeError: If query fails
    """
    cdef cf.Boolean is_open
    cdef cf.OSStatus status = at.AUGraphIsOpen(<at.AUGraph>graph_id, &is_open)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AUGraphIsOpen"))
    return bool(is_open)


def au_graph_is_initialized(long graph_id) -> bool:
    """Check if AUGraph is initialized

    Args:
        graph_id: AUGraph ID

    Returns:
        True if initialized, False otherwise

    Raises:
        RuntimeError: If query fails
    """
    cdef cf.Boolean is_initialized
    cdef cf.OSStatus status = at.AUGraphIsInitialized(<at.AUGraph>graph_id, &is_initialized)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AUGraphIsInitialized"))
    return bool(is_initialized)


def au_graph_is_running(long graph_id) -> bool:
    """Check if AUGraph is running

    Args:
        graph_id: AUGraph ID

    Returns:
        True if running, False otherwise

    Raises:
        RuntimeError: If query fails
    """
    cdef cf.Boolean is_running
    cdef cf.OSStatus status = at.AUGraphIsRunning(<at.AUGraph>graph_id, &is_running)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AUGraphIsRunning"))
    return bool(is_running)


def au_graph_add_node(long graph_id, dict description) -> int:
    """Add a node to an AUGraph

    Args:
        graph_id: AUGraph ID
        description: AudioComponentDescription as dict with keys:
                    'type', 'subtype', 'manufacturer', 'flags', 'flags_mask'

    Returns:
        Node ID

    Raises:
        RuntimeError: If adding node fails
    """
    cdef at.AudioComponentDescription desc
    cdef at.AUNode node
    cdef cf.OSStatus status

    # Convert dict to AudioComponentDescription
    desc.componentType = description['type']
    desc.componentSubType = description['subtype']
    desc.componentManufacturer = description['manufacturer']
    desc.componentFlags = description.get('flags', 0)
    desc.componentFlagsMask = description.get('flags_mask', 0)

    status = at.AUGraphAddNode(<at.AUGraph>graph_id, &desc, &node)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AUGraphAddNode"))

    return node


def au_graph_remove_node(long graph_id, int node_id):
    """Remove a node from an AUGraph

    Args:
        graph_id: AUGraph ID
        node_id: Node ID to remove

    Raises:
        RuntimeError: If removing node fails
    """
    cdef cf.OSStatus status = at.AUGraphRemoveNode(<at.AUGraph>graph_id, <at.AUNode>node_id)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AUGraphRemoveNode"))


def au_graph_get_node_count(long graph_id) -> int:
    """Get the number of nodes in an AUGraph

    Args:
        graph_id: AUGraph ID

    Returns:
        Number of nodes

    Raises:
        RuntimeError: If query fails
    """
    cdef cf.UInt32 count
    cdef cf.OSStatus status = at.AUGraphGetNodeCount(<at.AUGraph>graph_id, &count)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AUGraphGetNodeCount"))
    return count


def au_graph_get_ind_node(long graph_id, int index) -> int:
    """Get node at index

    Args:
        graph_id: AUGraph ID
        index: Node index

    Returns:
        Node ID

    Raises:
        RuntimeError: If query fails
    """
    cdef at.AUNode node
    cdef cf.OSStatus status = at.AUGraphGetIndNode(<at.AUGraph>graph_id, index, &node)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AUGraphGetIndNode"))
    return node


def au_graph_node_info(long graph_id, int node_id) -> tuple:
    """Get information about a node

    Args:
        graph_id: AUGraph ID
        node_id: Node ID

    Returns:
        Tuple of (description_dict, audio_unit_id)

    Raises:
        RuntimeError: If query fails
    """
    cdef at.AudioComponentDescription desc
    cdef at.AudioUnit audio_unit
    cdef cf.OSStatus status

    status = at.AUGraphNodeInfo(<at.AUGraph>graph_id, <at.AUNode>node_id, &desc, &audio_unit)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AUGraphNodeInfo"))

    desc_dict = {
        'type': desc.componentType,
        'subtype': desc.componentSubType,
        'manufacturer': desc.componentManufacturer,
        'flags': desc.componentFlags,
        'flags_mask': desc.componentFlagsMask
    }

    return (desc_dict, <long>audio_unit)


def au_graph_connect_node_input(long graph_id, int source_node, int source_output,
                                  int dest_node, int dest_input):
    """Connect two nodes

    Args:
        graph_id: AUGraph ID
        source_node: Source node ID
        source_output: Source output bus number
        dest_node: Destination node ID
        dest_input: Destination input bus number

    Raises:
        RuntimeError: If connection fails
    """
    cdef cf.OSStatus status

    status = at.AUGraphConnectNodeInput(
        <at.AUGraph>graph_id,
        <at.AUNode>source_node,
        source_output,
        <at.AUNode>dest_node,
        dest_input
    )
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AUGraphConnectNodeInput"))


def au_graph_disconnect_node_input(long graph_id, int dest_node, int dest_input):
    """Disconnect a node's input

    Args:
        graph_id: AUGraph ID
        dest_node: Destination node ID
        dest_input: Destination input bus number

    Raises:
        RuntimeError: If disconnection fails
    """
    cdef cf.OSStatus status

    status = at.AUGraphDisconnectNodeInput(
        <at.AUGraph>graph_id,
        <at.AUNode>dest_node,
        dest_input
    )
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AUGraphDisconnectNodeInput"))


def au_graph_clear_connections(long graph_id):
    """Clear all connections in a graph

    Args:
        graph_id: AUGraph ID

    Raises:
        RuntimeError: If clearing connections fails
    """
    cdef cf.OSStatus status = at.AUGraphClearConnections(<at.AUGraph>graph_id)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AUGraphClearConnections"))


def au_graph_update(long graph_id) -> bool:
    """Update the graph after making changes

    Args:
        graph_id: AUGraph ID

    Returns:
        True if update completed, False if pending

    Raises:
        RuntimeError: If update fails
    """
    cdef cf.Boolean is_updated
    cdef cf.OSStatus status = at.AUGraphUpdate(<at.AUGraph>graph_id, &is_updated)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AUGraphUpdate"))
    return bool(is_updated)


def au_graph_get_cpu_load(long graph_id) -> float:
    """Get current CPU load of the graph

    Args:
        graph_id: AUGraph ID

    Returns:
        CPU load as percentage (0.0-1.0)

    Raises:
        RuntimeError: If query fails
    """
    cdef cf.Float32 cpu_load
    cdef cf.OSStatus status = at.AUGraphGetCPULoad(<at.AUGraph>graph_id, &cpu_load)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AUGraphGetCPULoad"))
    return cpu_load


def au_graph_get_max_cpu_load(long graph_id) -> float:
    """Get maximum CPU load of the graph since last query

    Args:
        graph_id: AUGraph ID

    Returns:
        Maximum CPU load as percentage (0.0-1.0)

    Raises:
        RuntimeError: If query fails
    """
    cdef cf.Float32 max_load
    cdef cf.OSStatus status = at.AUGraphGetMaxCPULoad(<at.AUGraph>graph_id, &max_load)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "AUGraphGetMaxCPULoad"))
    return max_load


# AUGraph error code getters
def get_au_graph_err_node_not_found() -> int:
    """Get error code for node not found"""
    return -10860

def get_au_graph_err_invalid_connection() -> int:
    """Get error code for invalid connection"""
    return -10861

def get_au_graph_err_output_node_err() -> int:
    """Get error code for output node error"""
    return -10862

def get_au_graph_err_cannot_do_in_current_context() -> int:
    """Get error code for cannot do in current context"""
    return -10863

def get_au_graph_err_invalid_audio_unit() -> int:
    """Get error code for invalid audio unit"""
    return -10864


# ============================================================================
# CoreAudioClock - Audio/MIDI Synchronization and Timing
# ============================================================================

def ca_clock_new() -> int:
    """Create a new CoreAudio clock

    Returns:
        Clock ID as integer

    Raises:
        RuntimeError: If clock creation fails
    """
    cdef at.CAClockRef clock_ref
    cdef cf.OSStatus status = at.CAClockNew(0, &clock_ref)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "CAClockNew"))
    return <long>clock_ref


def ca_clock_dispose(long clock_id):
    """Dispose a CoreAudio clock

    Args:
        clock_id: Clock ID to dispose

    Raises:
        RuntimeError: If disposal fails
    """
    cdef cf.OSStatus status = at.CAClockDispose(<at.CAClockRef>clock_id)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "CAClockDispose"))


def ca_clock_get_current_time(long clock_id, int time_format) -> dict:
    """Get current time from clock

    Args:
        clock_id: Clock ID
        time_format: Time format (use get_ca_clock_time_format_* functions)

    Returns:
        Dictionary with time information

    Raises:
        RuntimeError: If getting time fails
    """
    cdef at.CAClockTime clock_time
    cdef cf.OSStatus status = at.CAClockGetCurrentTime(
        <at.CAClockRef>clock_id,
        <at.CAClockTimeFormat>time_format,
        &clock_time
    )
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "CAClockGetCurrentTime"))

    result = {"format": clock_time.format}

    # Extract value based on format
    if clock_time.format == at.kCAClockTimeFormat_HostTime:
        result["value"] = clock_time.time.hostTime
    elif clock_time.format == at.kCAClockTimeFormat_Samples:
        result["value"] = clock_time.time.samples
    elif clock_time.format == at.kCAClockTimeFormat_Beats:
        result["value"] = clock_time.time.beats
    elif clock_time.format in (at.kCAClockTimeFormat_Seconds,
                                at.kCAClockTimeFormat_SMPTESeconds,
                                at.kCAClockTimeFormat_AbsoluteSeconds):
        result["value"] = clock_time.time.seconds
    elif clock_time.format == at.kCAClockTimeFormat_SMPTETime:
        result["value"] = {
            "hours": clock_time.time.smpte.mHours,
            "minutes": clock_time.time.smpte.mMinutes,
            "seconds": clock_time.time.smpte.mSeconds,
            "frames": clock_time.time.smpte.mFrames,
            "subframes": clock_time.time.smpte.mSubframes,
            "subframe_divisor": clock_time.time.smpte.mSubframeDivisor,
            "type": clock_time.time.smpte.mType,
            "flags": clock_time.time.smpte.mFlags
        }

    return result


def ca_clock_start(long clock_id):
    """Start the clock

    Args:
        clock_id: Clock ID

    Raises:
        RuntimeError: If starting clock fails
    """
    cdef cf.OSStatus status = at.CAClockStart(<at.CAClockRef>clock_id)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "CAClockStart"))


def ca_clock_stop(long clock_id):
    """Stop the clock

    Args:
        clock_id: Clock ID

    Raises:
        RuntimeError: If stopping clock fails
    """
    cdef cf.OSStatus status = at.CAClockStop(<at.CAClockRef>clock_id)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "CAClockStop"))


def ca_clock_set_play_rate(long clock_id, double rate):
    """Set playback rate

    Args:
        clock_id: Clock ID
        rate: Playback rate (1.0 = normal speed)

    Raises:
        RuntimeError: If setting rate fails
    """
    cdef cf.OSStatus status = at.CAClockSetPlayRate(<at.CAClockRef>clock_id, rate)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "CAClockSetPlayRate"))


def ca_clock_get_play_rate(long clock_id) -> float:
    """Get current playback rate

    Args:
        clock_id: Clock ID

    Returns:
        Current playback rate

    Raises:
        RuntimeError: If getting rate fails
    """
    cdef double rate
    cdef cf.OSStatus status = at.CAClockGetPlayRate(<at.CAClockRef>clock_id, &rate)
    if status != 0:
        raise RuntimeError(format_osstatus_error(status, "CAClockGetPlayRate"))
    return rate


def get_ca_clock_time_format_host_time() -> int:
    """Get time format for host time"""
    return at.kCAClockTimeFormat_HostTime

def get_ca_clock_time_format_samples() -> int:
    """Get time format for audio samples"""
    return at.kCAClockTimeFormat_Samples

def get_ca_clock_time_format_beats() -> int:
    """Get time format for musical beats"""
    return at.kCAClockTimeFormat_Beats

def get_ca_clock_time_format_seconds() -> int:
    """Get time format for seconds"""
    return at.kCAClockTimeFormat_Seconds

def get_ca_clock_time_format_smpte_time() -> int:
    """Get time format for SMPTE time structure"""
    return at.kCAClockTimeFormat_SMPTETime

# =============================================================================
# Cython-Optimized Audio Processing Operations
# =============================================================================
# High-performance audio processing functions using Cython optimizations:
# - Typed memoryviews for C-speed array access
# - nogil operations for parallel processing
# - Inline functions for zero overhead
# =============================================================================

# Type definitions for clarity
ctypedef double float64_t
ctypedef float float32_t
ctypedef short int16_t


# =============================================================================
# Inline utility functions (nogil for maximum performance)
# =============================================================================

cdef inline float32_t clip_float32(float32_t value, float32_t min_val, float32_t max_val) nogil:
    """Clip float32 value to range [min_val, max_val]."""
    if value < min_val:
        return min_val
    if value > max_val:
        return max_val
    return value


cdef inline int16_t clip_int16(int value) nogil:
    """Clip integer value to int16 range."""
    if value < -32768:
        return -32768
    if value > 32767:
        return 32767
    return <int16_t>value


cdef inline float64_t db_to_linear(float64_t db) nogil:
    """Convert decibels to linear gain."""
    return 10.0 ** (db / 20.0)


cdef inline float64_t linear_to_db(float64_t linear) nogil:
    """Convert linear gain to decibels."""
    if linear <= 0.0:
        return -100.0  # Effectively -inf
    return 20.0 * log10(linear)


# =============================================================================
# Audio buffer operations (with GIL release)
# =============================================================================

@cython.boundscheck(False)
@cython.wraparound(False)
def normalize_audio_float32(float32_t[:, ::1] audio_data, float32_t target_peak=0.9):
    """Normalize audio to target peak level.

    Args:
        audio_data: 2D array (frames, channels) of float32 audio data
        target_peak: Target peak level (0.0 to 1.0)

    Returns:
        None (modifies audio_data in-place)

    Note:
        This function releases the GIL for parallel processing.
    """
    cdef int frames = audio_data.shape[0]
    cdef int channels = audio_data.shape[1]
    cdef float32_t max_val = 0.0
    cdef float32_t gain
    cdef int i, j

    # Find peak value (with GIL released)
    with nogil:
        for i in range(frames):
            for j in range(channels):
                if fabs(audio_data[i, j]) > max_val:
                    max_val = fabs(audio_data[i, j])

        # Calculate and apply gain
        if max_val > 0.0:
            gain = target_peak / max_val
            for i in range(frames):
                for j in range(channels):
                    audio_data[i, j] *= gain


@cython.boundscheck(False)
@cython.wraparound(False)
def apply_gain_float32(float32_t[:, ::1] audio_data, float32_t gain_db):
    """Apply gain in decibels to audio data.

    Args:
        audio_data: 2D array (frames, channels) of float32 audio data
        gain_db: Gain in decibels

    Returns:
        None (modifies audio_data in-place)
    """
    cdef int frames = audio_data.shape[0]
    cdef int channels = audio_data.shape[1]
    cdef float32_t linear_gain = <float32_t>db_to_linear(gain_db)
    cdef int i, j

    with nogil:
        for i in range(frames):
            for j in range(channels):
                audio_data[i, j] *= linear_gain


cdef int _check_shape(str name, Py_ssize_t frames, Py_ssize_t channels,
                      Py_ssize_t want_frames, Py_ssize_t want_channels) except -1:
    """Raise ValueError unless (frames, channels) equals the wanted shape."""
    if frames != want_frames or channels != want_channels:
        raise ValueError(
            f"{name} has shape ({frames}, {channels}), "
            f"expected ({want_frames}, {want_channels})"
        )
    return 0


@cython.boundscheck(False)
@cython.wraparound(False)
def mix_audio_float32(float32_t[:, ::1] output not None, float32_t[:, ::1] input1 not None,
                      float32_t[:, ::1] input2 not None, float32_t mix_ratio=0.5):
    """Mix two audio buffers.

    Args:
        output: Output buffer (frames, channels)
        input1: First input buffer (frames, channels)
        input2: Second input buffer (frames, channels)
        mix_ratio: Mix ratio (0.0 = all input1, 1.0 = all input2)

    Returns:
        None (writes to output buffer)
    """
    cdef int frames = output.shape[0]
    cdef int channels = output.shape[1]
    cdef float32_t ratio1 = 1.0 - mix_ratio
    cdef float32_t ratio2 = mix_ratio
    cdef int i, j

    _check_shape("input1", input1.shape[0], input1.shape[1], frames, channels)
    _check_shape("input2", input2.shape[0], input2.shape[1], frames, channels)

    with nogil:
        for i in range(frames):
            for j in range(channels):
                output[i, j] = input1[i, j] * ratio1 + input2[i, j] * ratio2


@cython.boundscheck(False)
@cython.wraparound(False)
def convert_float32_to_int16(float32_t[:, ::1] float_data not None, int16_t[:, ::1] int_data not None):
    """Convert float32 audio to int16.

    Args:
        float_data: Input float32 data (frames, channels) in range [-1.0, 1.0]
        int_data: Output int16 data (frames, channels)

    Returns:
        None (writes to int_data buffer)
    """
    cdef int frames = float_data.shape[0]
    cdef int channels = float_data.shape[1]
    cdef int i, j
    cdef int value

    _check_shape("int_data", int_data.shape[0], int_data.shape[1], frames, channels)

    with nogil:
        for i in range(frames):
            for j in range(channels):
                value = <int>(float_data[i, j] * 32767.0)
                int_data[i, j] = clip_int16(value)


@cython.boundscheck(False)
@cython.wraparound(False)
def convert_int16_to_float32(int16_t[:, ::1] int_data not None, float32_t[:, ::1] float_data not None):
    """Convert int16 audio to float32.

    Args:
        int_data: Input int16 data (frames, channels)
        float_data: Output float32 data (frames, channels) in range [-1.0, 1.0]

    Returns:
        None (writes to float_data buffer)
    """
    cdef int frames = int_data.shape[0]
    cdef int channels = int_data.shape[1]
    cdef int i, j

    _check_shape("float_data", float_data.shape[0], float_data.shape[1], frames, channels)

    with nogil:
        for i in range(frames):
            for j in range(channels):
                float_data[i, j] = <float32_t>int_data[i, j] / 32768.0


# =============================================================================
# Stereo/Mono conversions
# =============================================================================

@cython.boundscheck(False)
@cython.wraparound(False)
def stereo_to_mono_float32(float32_t[:, ::1] stereo_data not None, float32_t[::1] mono_data not None):
    """Convert stereo audio to mono by averaging channels.

    Args:
        stereo_data: Input stereo data (frames, 2)
        mono_data: Output mono data (frames,)

    Returns:
        None (writes to mono_data buffer)
    """
    cdef int frames = stereo_data.shape[0]
    cdef int i

    _check_shape("stereo_data", frames, stereo_data.shape[1], frames, 2)
    _check_shape("mono_data", mono_data.shape[0], 1, frames, 1)

    with nogil:
        for i in range(frames):
            mono_data[i] = (stereo_data[i, 0] + stereo_data[i, 1]) * 0.5


@cython.boundscheck(False)
@cython.wraparound(False)
def mono_to_stereo_float32(float32_t[::1] mono_data not None, float32_t[:, ::1] stereo_data not None):
    """Convert mono audio to stereo by duplicating channel.

    Args:
        mono_data: Input mono data (frames,)
        stereo_data: Output stereo data (frames, 2)

    Returns:
        None (writes to stereo_data buffer)
    """
    cdef int frames = mono_data.shape[0]
    cdef int i

    _check_shape("stereo_data", stereo_data.shape[0], stereo_data.shape[1], frames, 2)

    with nogil:
        for i in range(frames):
            stereo_data[i, 0] = mono_data[i]
            stereo_data[i, 1] = mono_data[i]


# =============================================================================
# Fade operations
# =============================================================================

@cython.boundscheck(False)
@cython.wraparound(False)
def apply_fade_in_float32(float32_t[:, ::1] audio_data, int fade_frames):
    """Apply linear fade-in to audio data.

    Args:
        audio_data: Audio data (frames, channels)
        fade_frames: Number of frames for fade-in

    Returns:
        None (modifies audio_data in-place)
    """
    cdef int frames = audio_data.shape[0]
    cdef int channels = audio_data.shape[1]
    cdef int actual_fade = min(fade_frames, frames)
    cdef float32_t gain
    cdef int i, j

    with nogil:
        for i in range(actual_fade):
            gain = <float32_t>i / <float32_t>actual_fade
            for j in range(channels):
                audio_data[i, j] *= gain


@cython.boundscheck(False)
@cython.wraparound(False)
def apply_fade_out_float32(float32_t[:, ::1] audio_data, int fade_frames):
    """Apply linear fade-out to audio data.

    Args:
        audio_data: Audio data (frames, channels)
        fade_frames: Number of frames for fade-out

    Returns:
        None (modifies audio_data in-place)
    """
    cdef int frames = audio_data.shape[0]
    cdef int channels = audio_data.shape[1]
    cdef int actual_fade = min(fade_frames, frames)
    cdef int start_frame = frames - actual_fade
    cdef float32_t gain
    cdef int i, j

    with nogil:
        for i in range(actual_fade):
            gain = 1.0 - (<float32_t>i / <float32_t>actual_fade)
            for j in range(channels):
                audio_data[start_frame + i, j] *= gain


# =============================================================================
# Signal analysis
# =============================================================================

@cython.boundscheck(False)
@cython.wraparound(False)
def calculate_rms_float32(float32_t[:, ::1] audio_data):
    """Calculate RMS (Root Mean Square) level of audio.

    Args:
        audio_data: Audio data (frames, channels)

    Returns:
        RMS level as float
    """
    cdef int frames = audio_data.shape[0]
    cdef int channels = audio_data.shape[1]
    cdef float64_t sum_squares = 0.0
    cdef int i, j
    cdef float32_t sample

    with nogil:
        for i in range(frames):
            for j in range(channels):
                sample = audio_data[i, j]
                sum_squares += sample * sample

    return sqrt(sum_squares / (frames * channels))


@cython.boundscheck(False)
@cython.wraparound(False)
def calculate_peak_float32(float32_t[:, ::1] audio_data):
    """Calculate peak level of audio.

    Args:
        audio_data: Audio data (frames, channels)

    Returns:
        Peak level as float
    """
    cdef int frames = audio_data.shape[0]
    cdef int channels = audio_data.shape[1]
    cdef float32_t peak = 0.0
    cdef int i, j
    cdef float32_t abs_val

    with nogil:
        for i in range(frames):
            for j in range(channels):
                abs_val = fabs(audio_data[i, j])
                if abs_val > peak:
                    peak = abs_val

    return peak


# =============================================================================
# Python wrapper functions with NumPy array creation
# =============================================================================

def normalize_audio(audio_data, float target_peak=0.9):
    """Normalize audio to target peak level (NumPy wrapper).

    Args:
        audio_data: NumPy array of float32 audio data
        target_peak: Target peak level (0.0 to 1.0)

    Returns:
        Normalized audio array

    Example:
        >>> import numpy as np
        >>> import coremusic as cm
        >>> audio = np.random.randn(44100, 2).astype(np.float32)
        >>> normalized = cm.normalize_audio(audio, target_peak=0.8)
    """
    import numpy as np

    if audio_data.dtype != np.float32:
        audio_data = audio_data.astype(np.float32)

    if audio_data.ndim == 1:
        audio_data = audio_data.reshape(-1, 1)

    result = audio_data.copy()
    normalize_audio_float32(result, target_peak)
    return result


def apply_gain(audio_data, float gain_db):
    """Apply gain in decibels (NumPy wrapper).

    Args:
        audio_data: NumPy array of float32 audio data
        gain_db: Gain in decibels

    Returns:
        Audio with gain applied

    Example:
        >>> import numpy as np
        >>> import coremusic as cm
        >>> audio = np.random.randn(44100, 2).astype(np.float32)
        >>> louder = cm.apply_gain(audio, gain_db=6.0)  # +6dB
    """
    import numpy as np

    if audio_data.dtype != np.float32:
        audio_data = audio_data.astype(np.float32)

    if audio_data.ndim == 1:
        audio_data = audio_data.reshape(-1, 1)

    result = audio_data.copy()
    apply_gain_float32(result, gain_db)
    return result


def calculate_rms(audio_data):
    """Calculate RMS level (NumPy wrapper).

    Args:
        audio_data: NumPy array of float32 audio data

    Returns:
        RMS level as float

    Example:
        >>> import numpy as np
        >>> import coremusic as cm
        >>> audio = np.random.randn(44100, 2).astype(np.float32) * 0.5
        >>> rms = cm.calculate_rms(audio)
        >>> print(f"RMS level: {rms:.4f}")
    """
    import numpy as np

    if audio_data.dtype != np.float32:
        audio_data = audio_data.astype(np.float32)

    if audio_data.ndim == 1:
        audio_data = audio_data.reshape(-1, 1)

    return calculate_rms_float32(audio_data)


def calculate_peak(audio_data):
    """Calculate peak level (NumPy wrapper).

    Args:
        audio_data: NumPy array of float32 audio data

    Returns:
        Peak level as float

    Example:
        >>> import numpy as np
        >>> import coremusic as cm
        >>> audio = np.random.randn(44100, 2).astype(np.float32) * 0.5
        >>> peak = cm.calculate_peak(audio)
        >>> print(f"Peak level: {peak:.4f}")
    """
    import numpy as np

    if audio_data.dtype != np.float32:
        audio_data = audio_data.astype(np.float32)

    if audio_data.ndim == 1:
        audio_data = audio_data.reshape(-1, 1)

    return calculate_peak_float32(audio_data)
