from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import soundfile as sf
from pydub import AudioSegment


def concat_with_crossfade(wavs: List[str], crossfade_ms: int = 120) -> AudioSegment:
    seg: Optional[AudioSegment] = None
    for w in wavs:
        a = AudioSegment.from_file(w)
        if seg is None:
            seg = a
        else:
            seg = seg.append(a, crossfade=int(max(0, crossfade_ms)))
    return seg or AudioSegment.silent(duration=1)


def export_wav(seg: AudioSegment, out_path: str) -> str:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    seg.export(out_path, format="wav")
    return out_path


def lufs_normalize_wav(in_wav: str, out_wav: str, target_lufs: float = -14.0) -> Tuple[str, str]:
    """
    Echte LUFS-Normalisierung (falls pyloudnorm vorhanden).
    Fallback: RMS-ähnlich über pydub normalize.
    """
    try:
        import pyloudnorm as pyln

        audio, rate = sf.read(in_wav)
        if audio.ndim == 1:
            audio_m = audio
        else:
            audio_m = np.mean(audio, axis=1)
        meter = pyln.Meter(rate)
        loudness = meter.integrated_loudness(audio_m)
        norm_audio = pyln.normalize.loudness(audio, loudness, target_lufs)
        Path(out_wav).parent.mkdir(parents=True, exist_ok=True)
        sf.write(out_wav, norm_audio, rate)
        return out_wav, f"LUFS: {loudness:.2f} -> {target_lufs:.2f}"
    except Exception as e:
        # Fallback (nicht LUFS-genau, aber besser als nichts)
        seg = AudioSegment.from_file(in_wav)
        seg2 = seg.normalize()
        export_wav(seg2, out_wav)
        return out_wav, f"Fallback normalize (pydub). Grund: {type(e).__name__}"


def mix_two(
    instrumental_wav: str,
    vocal_wav: str,
    *,
    instrumental_gain_db: float = 0.0,
    vocal_gain_db: float = 0.0,
) -> AudioSegment:
    instr = AudioSegment.from_file(instrumental_wav) + float(instrumental_gain_db)
    voc = AudioSegment.from_file(vocal_wav) + float(vocal_gain_db)
    if len(voc) > len(instr):
        instr = instr * int(len(voc) / len(instr) + 1)
    return instr.overlay(voc)

