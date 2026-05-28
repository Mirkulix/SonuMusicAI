from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple


class MusicGenNotAvailable(RuntimeError):
    pass


def generate_musicgen(
    prompt: str,
    *,
    duration_s: int,
    model_name: str,
    out_wav: str,
) -> Tuple[str, str]:
    """
    Wrapper um AudioCraft/MusicGen. Wir halten das isoliert, damit der Rest der App
    ohne audiocraft laufen kann.
    """
    try:
        from audiocraft.models import MusicGen
        import soundfile as sf
    except Exception as e:
        raise MusicGenNotAvailable(
            "MusicGen (audiocraft) nicht installiert. Installiere optional:\n"
            "  pip install -r requirements-musicgen.txt\n\n"
            f"Fehler: {type(e).__name__}: {e}"
        )

    # Viele Setups sind bei >30s instabil oder extrem langsam.
    # Für Multi-Minuten-Tracks: lieber mehrere Sections generieren und stitch'en.
    duration_s = int(max(4, min(duration_s, 30)))
    Path(out_wav).parent.mkdir(parents=True, exist_ok=True)

    mg = MusicGen.get_pretrained(model_name)
    mg.set_generation_params(duration=duration_s)
    wav = mg.generate([prompt])[0].cpu()

    wav_np = wav.numpy().T
    sf.write(out_wav, wav_np, mg.sample_rate)
    return out_wav, f"MusicGen OK ({model_name}, {duration_s}s)"
