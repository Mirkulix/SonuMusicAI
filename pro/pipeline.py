import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .llm_client import LLMConfig, LLMError, chat_completion, json_from_llm


@dataclass
class SectionPlan:
    name: str
    duration_s: int
    prompt_addition: str
    lyrics: str


@dataclass
class SongPlan:
    title: str
    bpm: int
    key: str
    genre: str
    sections: List[SectionPlan]


SYSTEM_SONGWRITER = (
    "Du bist ein professioneller Music Producer & Songwriter. "
    "Du lieferst präzise, strukturierte, umsetzbare Outputs. "
    "Wenn du JSON ausgibst, dann NUR JSON (ohne Erklärtext)."
)


def build_song_plan(
    cfg: LLMConfig,
    *,
    user_prompt: str,
    language: str = "de",
    genre: str = "modern pop",
    bpm: int = 124,
    sections: Optional[List[str]] = None,
    section_duration_s: int = 12,
    api_key_override: Optional[str] = None,
    base_url_override: Optional[str] = None,
    model_override: Optional[str] = None,
) -> SongPlan:
    """
    Erstellt einen Song-Plan als JSON: Title, BPM, Key, Sections mit Lyrics & Prompt-Additions.
    Der Plan ist so gebaut, dass er direkt als Segment-Prompts für Musikgen dienen kann.
    """
    if sections is None:
        sections = ["intro", "verse", "pre-chorus", "chorus", "verse2", "chorus2", "outro"]

    user = f"""
Erstelle einen Song-Plan für folgendes Briefing:

BRIEFING:
- Ziel: maximal 'pro' klingend (modern, radio-mix), ohne generische Floskeln.
- Sprache der Lyrics: {language}
- Genre: {genre}
- BPM: {bpm}
- User-Idee: {user_prompt}
- Sections: {sections}
- Dauer pro Section: ca. {section_duration_s}s

FORMAT:
Gib NUR JSON zurück mit diesem Schema:
{{
  "title": "…",
  "bpm": {bpm},
  "key": "z.B. A minor",
  "genre": "{genre}",
  "sections": [
    {{
      "name": "intro",
      "duration_s": {section_duration_s},
      "prompt_addition": "kurze, sehr konkrete Audio-Prompt-Erweiterung (Instrumente, Mix, Groove, Strukturhinweise)",
      "lyrics": "Lyrics nur für diese Section (leer für rein instrumentale Sections ok)"
    }}
  ]
}}
"""

    text, _raw = chat_completion(
        cfg,
        messages=[{"role": "system", "content": SYSTEM_SONGWRITER}, {"role": "user", "content": user}],
        temperature=0.9,
        max_tokens=1800,
        api_key_override=api_key_override,
        base_url_override=base_url_override,
        model_override=model_override,
    )

    try:
        data = json_from_llm(text)
    except Exception as e:
        raise LLMError(f"Konnte Song-Plan JSON nicht parsen: {type(e).__name__}: {e}\n\nOutput:\n{text[:2000]}")

    sp = SongPlan(
        title=str(data.get("title") or "Untitled"),
        bpm=int(data.get("bpm") or bpm),
        key=str(data.get("key") or "A minor"),
        genre=str(data.get("genre") or genre),
        sections=[],
    )
    for sec in data.get("sections", []):
        sp.sections.append(
            SectionPlan(
                name=str(sec.get("name") or "section"),
                duration_s=int(sec.get("duration_s") or section_duration_s),
                prompt_addition=str(sec.get("prompt_addition") or ""),
                lyrics=str(sec.get("lyrics") or ""),
            )
        )
    if not sp.sections:
        raise LLMError("Song-Plan enthält keine Sections.")
    return sp


def section_to_music_prompt(
    song: SongPlan,
    section: SectionPlan,
    *,
    base_style: str,
) -> str:
    """
    Kombiniert User-Style + Song-Metadaten + Section-Hinweise zu einem MusicGen-Prompt.
    """
    bits = [
        base_style.strip(),
        f"genre: {song.genre}",
        f"tempo: {song.bpm} bpm",
        f"key: {song.key}",
        f"section: {section.name}",
    ]
    if section.prompt_addition:
        bits.append(section.prompt_addition.strip())
    # MusicGen kann mit zu langen Prompts schlechter werden; wir halten es kompakt.
    return " | ".join([b for b in bits if b])


def plan_to_markdown(song: SongPlan) -> str:
    lines = [f"# {song.title}", f"- Genre: {song.genre}", f"- BPM: {song.bpm}", f"- Key: {song.key}", ""]
    for s in song.sections:
        lines.append(f"## {s.name} ({s.duration_s}s)")
        if s.prompt_addition:
            lines.append(f"**Prompt Add:** {s.prompt_addition}")
        if s.lyrics:
            lines.append("\n**Lyrics:**\n")
            lines.append(s.lyrics.strip())
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def plan_to_json(song: SongPlan) -> str:
    return json.dumps(
        {
            "title": song.title,
            "bpm": song.bpm,
            "key": song.key,
            "genre": song.genre,
            "sections": [
                {
                    "name": s.name,
                    "duration_s": s.duration_s,
                    "prompt_addition": s.prompt_addition,
                    "lyrics": s.lyrics,
                }
                for s in song.sections
            ],
        },
        ensure_ascii=False,
        indent=2,
    )

