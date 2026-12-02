"""Native C++ core (ctypes, no extra libraries): reads/writes the raw PCM numbers of WAV files and turns them into log-mel frames
as a stream, chunk by chunk, with the same result as voicelab.audio.log_mel. Compiled on first use with g++ (-O3, no fast-math, so
results are reproducible); available() is False when no compiler exists and callers then use the NumPy path.
"""
import ctypes, os, subprocess
import numpy as np
from .. import audio

_DIR = os.path.dirname(os.path.abspath(__file__))
_SO = os.path.join(_DIR, "libvoicelab_core.so")
_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    src = os.path.join(_DIR, "core.cpp")
    if not os.path.exists(_SO) or os.path.getmtime(_SO) < os.path.getmtime(src):
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", "-std=c++17", "-w", src, "-o", _SO], check=True)
    L = ctypes.CDLL(_SO)
    P = ctypes.c_void_p
    L.vl_stream_new.restype = P; L.vl_stream_new.argtypes = [ctypes.c_int, P, P]
    L.vl_stream_free.argtypes = [P]
    L.vl_stream_push.restype = ctypes.c_int; L.vl_stream_push.argtypes = [P, P, ctypes.c_int, P, ctypes.c_int]
    L.vl_stream_flush.restype = ctypes.c_int; L.vl_stream_flush.argtypes = [P, P, ctypes.c_int]
    L.vl_read_wav16.restype = ctypes.c_int; L.vl_read_wav16.argtypes = [ctypes.c_char_p, P, ctypes.c_int, P]
    L.vl_write_wav16.restype = ctypes.c_int; L.vl_write_wav16.argtypes = [ctypes.c_char_p, P, ctypes.c_int, ctypes.c_int]
    _lib = L
    return L


def available():
    try:
        _load(); return True
    except Exception:
        return False


def read_pcm(path, max_samples=1 << 28):
    """-> (int16 array, sample rate): the raw numbers stored in a PCM16 WAV file"""
    L = _load(); out = np.empty(max_samples if max_samples < (1 << 28) else os.path.getsize(path) // 2, np.int16); sr = ctypes.c_int(0)
    n = L.vl_read_wav16(path.encode(), out.ctypes.data, len(out), ctypes.byref(sr))
    if n < 0:
        raise ValueError(f"{path}: not a PCM16 WAV (code {n})")
    return out[:n].copy(), sr.value


def write_pcm(path, pcm, sr=audio.SR):
    L = _load(); pcm = np.ascontiguousarray(pcm, np.int16)
    if L.vl_write_wav16(path.encode(), pcm.ctypes.data, len(pcm), sr) < 0:
        raise OSError(path)


class LogMelStream:
    """push(int16 chunk) -> new log-mel frames (float32, n_mels columns); flush() at the end. Any chunk sizes give the same frames."""

    def __init__(self, n_mels=None):
        self.L = _load(); fb = np.ascontiguousarray(audio.mel_bank(n_mels)[0], np.float64); self.nm = fb.shape[0]
        self.win = np.ascontiguousarray(audio.WIN, np.float64)
        self.h = self.L.vl_stream_new(self.nm, fb.ctypes.data, self.win.ctypes.data)
        self._fb = fb

    def _out(self, n):
        return np.empty((n, self.nm), np.float32)

    def push(self, pcm):
        pcm = np.ascontiguousarray(pcm, np.int16); mx = len(pcm) // audio.HOP + 3; out = self._out(mx)
        n = self.L.vl_stream_push(self.h, pcm.ctypes.data, len(pcm), out.ctypes.data, mx)
        return out[:n]

    def flush(self):
        out = self._out(4); n = self.L.vl_stream_flush(self.h, out.ctypes.data, 4)
        return out[:n]

    def close(self):
        if self.h:
            self.L.vl_stream_free(self.h); self.h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
