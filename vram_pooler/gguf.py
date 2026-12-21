"""
GGUF file header/metadata inspector (pure stdlib).

Reads the GGUF v2/v3 header, scalar metadata, and tensor descriptors to report
the real model architecture, parameter count, file size, and quantization
type.  No model weights are loaded into memory.
"""

from __future__ import annotations

import os
import struct

GGUF_MAGIC = b"GGUF"

# GGUF value types
_UINT8, _INT8, _UINT16, _INT16, _UINT32, _INT32, _FLOAT32, _BOOL, _STRING, _ARRAY, _UINT64, _INT64, _FLOAT64 = range(13)

_SCALAR_FORMATS = {
    _UINT8: "<B",
    _INT8: "<b",
    _UINT16: "<H",
    _INT16: "<h",
    _UINT32: "<I",
    _INT32: "<i",
    _FLOAT32: "<f",
    _BOOL: "<?",
    _UINT64: "<Q",
    _INT64: "<q",
    _FLOAT64: "<d",
}

# Common llama.cpp general.file_type values -> human-readable quantization
FILE_TYPE_NAMES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
}

_MAX_STRING_BYTES = 64 * 1024 * 1024


class GGUFError(ValueError):
    pass


def _read_exact(fh, n: int) -> bytes:
    data = fh.read(n)
    if len(data) != n:
        raise GGUFError("Unexpected end of file while reading GGUF header")
    return data


def _read_string(fh) -> str:
    (length,) = struct.unpack("<Q", _read_exact(fh, 8))
    if length > _MAX_STRING_BYTES:
        raise GGUFError(f"String length {length} exceeds safety limit")
    return _read_exact(fh, length).decode("utf-8", errors="replace")


def _skip_value(fh, vtype: int):
    if vtype in _SCALAR_FORMATS:
        fh.seek(struct.calcsize(_SCALAR_FORMATS[vtype]), os.SEEK_CUR)
        return None
    if vtype == _STRING:
        (length,) = struct.unpack("<Q", _read_exact(fh, 8))
        fh.seek(length, os.SEEK_CUR)
        return None
    if vtype == _ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(fh, 12))
        if elem_type in _SCALAR_FORMATS:
            fh.seek(struct.calcsize(_SCALAR_FORMATS[elem_type]) * count, os.SEEK_CUR)
        elif elem_type == _STRING:
            for _ in range(count):
                (length,) = struct.unpack("<Q", _read_exact(fh, 8))
                fh.seek(length, os.SEEK_CUR)
        elif elem_type == _ARRAY:
            for _ in range(count):
                _skip_value(fh, _ARRAY)
        else:
            raise GGUFError(f"Unknown GGUF array element type {elem_type}")
        return None
    raise GGUFError(f"Unknown GGUF value type {vtype}")


def _read_value(fh, vtype: int):
    if vtype in _SCALAR_FORMATS:
        return struct.unpack(_SCALAR_FORMATS[vtype], _read_exact(fh, struct.calcsize(_SCALAR_FORMATS[vtype])))[0]
    if vtype == _STRING:
        return _read_string(fh)
    # Arrays (e.g. tokenizer vocab) are skipped to keep memory bounded.
    _skip_value(fh, vtype)
    return None


def inspect_gguf(path: str, max_metadata: int = 200) -> dict:
    """Parse a GGUF file header and tensor table."""
    if not os.path.isfile(path):
        raise GGUFError(f"File not found: {path}")
    file_size = os.path.getsize(path)
    if file_size < 24:
        raise GGUFError("File is too small to be a GGUF model")

    metadata = {}
    param_count = 0
    tensor_count = 0
    architecture = ""
    file_type = None

    with open(path, "rb") as fh:
        magic = _read_exact(fh, 4)
        if magic != GGUF_MAGIC:
            raise GGUFError(f"Not a GGUF file (magic={magic!r})")
        (version,) = struct.unpack("<I", _read_exact(fh, 4))
        if version not in (2, 3):
            raise GGUFError(f"Unsupported GGUF version {version}")
        tensor_count, kv_count = struct.unpack("<QQ", _read_exact(fh, 16))

        for i in range(kv_count):
            key = _read_string(fh)
            (vtype,) = struct.unpack("<I", _read_exact(fh, 4))
            value = _read_value(fh, vtype)
            if i < max_metadata and value is not None:
                metadata[key] = value
            if key == "general.architecture" and isinstance(value, str):
                architecture = value
            elif key == "general.file_type" and isinstance(value, int):
                file_type = value

        # Tensor descriptors: name, n_dims, dims[], ggml_type, offset
        for _ in range(tensor_count):
            _name = _read_string(fh)
            (n_dims,) = struct.unpack("<I", _read_exact(fh, 4))
            dims = struct.unpack(f"<{n_dims}Q", _read_exact(fh, 8 * n_dims)) if n_dims else ()
            element_count = 1
            for d in dims:
                element_count *= int(d)
            param_count += element_count
            fh.seek(4 + 8, os.SEEK_CUR)  # ggml_type (uint32) + offset (uint64)

    quant_name = FILE_TYPE_NAMES.get(file_type, f"file_type_{file_type}") if file_type is not None else "unknown"

    return {
        "path": os.path.abspath(path),
        "gguf_version": version,
        "architecture": architecture or metadata.get("general.architecture", "unknown"),
        "name": metadata.get("general.name", os.path.basename(path)),
        "file_type": file_type,
        "quantization": quant_name,
        "tensor_count": tensor_count,
        "param_count": param_count,
        "params_b": round(param_count / 1e9, 3),
        "file_size_bytes": file_size,
        "file_size_gb": round(file_size / (1024 ** 3), 3),
        "bytes_per_param": round(file_size / param_count, 4) if param_count else None,
        "metadata": metadata,
    }


def inspect_gguf_bytes(data: bytes, *, max_metadata: int = 200) -> dict:
    """Convenience wrapper for in-memory GGUF headers (used by tests)."""
    import tempfile

    fd, tmp_path = tempfile.mkstemp(suffix=".gguf")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        return inspect_gguf(tmp_path, max_metadata=max_metadata)
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
