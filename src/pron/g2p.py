"""Canonical en-us IPA phones from espeak-ng (through the espeakng-loader library)."""
import ctypes
import os
import re

import espeakng_loader

# Fixed inventory, so the posterior space and feature meaning do not depend on the transcript.
EN_PHONES = ("p b t d k ɡ f v θ ð s z ʃ ʒ h tʃ dʒ m n ŋ l ɹ j w ɾ ʔ n̩ l̩ "
             "iː ɪ i ɛ æ ɑː ɑ ɔː ɔ ʊ uː u ʌ ə ɐ ɚ ɜː ɝ ᵻ eɪ aɪ ɔɪ aʊ oʊ o e a").split()
_STRESS = re.compile("[ˈˌ]")
_lib = None


def _espeak():
    global _lib
    if _lib is None:
        lib = ctypes.CDLL(espeakng_loader.get_library_path())
        lib.espeak_Initialize.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        lib.espeak_TextToPhonemes.restype = ctypes.c_char_p
        lib.espeak_TextToPhonemes.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_int, ctypes.c_int]
        root = os.path.dirname(espeakng_loader.get_data_path()).encode()
        if lib.espeak_Initialize(2, 0, root, 0) <= 0 or lib.espeak_SetVoiceByName(b"en-us") != 0:
            raise RuntimeError("espeak-ng initialisation failed")
        _lib = lib
    return _lib


def raw_phones(text):
    """espeak phone tokens for text, without stress marks."""
    lib = _espeak()
    buf = ctypes.c_char_p(text.encode("utf-8"))
    ptr = ctypes.pointer(buf)
    out = []
    while buf.value:
        res = lib.espeak_TextToPhonemes(ptr, 1, 2 | (ord("_") << 8))  # UTF-8 input, IPA, "_" separator
        for tok in re.split(r"[_\s]+", _STRESS.sub("", (res or b"").decode("utf-8"))):
            if tok:
                out.append(tok)
    return out


def to_inventory(tokens, inventory):
    """Map tokens to the inventory, splitting compounds by longest match. Returns (phones, n_dropped)."""
    by_len = sorted(inventory, key=len, reverse=True)
    out, dropped = [], 0
    for tok in tokens:
        i = 0
        while i < len(tok):
            hit = next((p for p in by_len if tok.startswith(p, i)), None)
            if hit is None:
                dropped += 1
                i += 1
            else:
                out.append(hit)
                i += len(hit)
    return out, dropped
