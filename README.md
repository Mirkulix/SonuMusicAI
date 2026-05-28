# suno-open-mvp (MVP)

Ein **Suno-ähnlicher** Open-Source-Prototyp als **Pipeline**:

1) **Prompt → Instrumental** (MusicGen / AudioCraft – falls lauffähig in deiner Umgebung)  
2) **Guide-Vocal → deine Stimme** (RVC/So-VITS-SVC – *optional*, via externer Installation)  
3) **Mixdown** (Instrumental + Vocals)

> Wichtiger Realismus-Hinweis: Das ist **nicht** “Text → fertiger Song” in einem Modell wie Suno, sondern ein MVP, das die Bausteine zusammenbringt.

---

## Voraussetzungen

### Hardware
- NVIDIA GPU (du hast eine RTX 2000 – das ist gut; VRAM kann aber knapp sein)

### Software (Windows)
- Python 3.10 oder 3.11
- Git
- **FFmpeg** im PATH (für Audio-Export / pydub)
- Aktueller NVIDIA-Treiber

> Falls MusicGen unter Windows Probleme macht: **WSL2 (Ubuntu) + NVIDIA CUDA** ist oft der stressfreiere Weg. Der Code hier bleibt gleich, nur das Setup ist anders.

---

## Quickstart (lokal)

1) Dependencies installieren:
```powershell
cd .\suno-open-mvp
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -r requirements.txt
```

2) GPU-Check:
```powershell
python .\scripts\check_gpu.py
```

3) App starten:
```powershell
python .\app.py
```
Dann im Browser die angezeigte Gradio-URL öffnen.

---

## Profi-Version: LLM + Keys

Für den PRO-Tab (Song-Plan, Lyrics, Segment-Prompts) kannst du ein LLM per API nutzen:

1) Datei `.env.example` nach `.env` kopieren und Werte eintragen.
2) Provider wählen:
   - **OpenAI**: `LLM_PROVIDER=openai` + `OPENAI_API_KEY=...`
   - **DeepSeek** (OpenAI-kompatibel): `LLM_PROVIDER=deepseek`, `OPENAI_BASE_URL=https://api.deepseek.com/v1`, `OPENAI_API_KEY=...`
   - **Gemini**: `LLM_PROVIDER=gemini` + `GEMINI_API_KEY=...`

Die Keys werden in der App **nicht gespeichert**; du kannst sie alternativ auch in der UI pro Session einfügen.

---

## Studio-V1 (Projekt + Aufnahme + Multi-Minuten-Tracks)

### Multi-Minuten
MusicGen läuft am stabilsten bei **kurzen Segmenten (10–30s)**. Für Tracks von mehreren Minuten:
- Im **PRO-Tab** einen Plan mit vielen Sections erzeugen (z.B. 10–20 Sections à 15–20s)
- Pro Section mehrere Kandidaten generieren
- Die besten auswählen und **stitch + master** ausführen

So bekommst du echte Songlängen (2–4+ Minuten) über Arrangement statt über “ein einzelnes langes Sample”.

### Stimme aufnehmen
- Tab **STUDIO) Projekt + Aufnahme**
- Projekt erstellen
- Aufnahme direkt im Browser aufnehmen (oder WAV/MP3 hochladen)
- Aufnahme speichern und später für RVC/Voice-Conversion nutzen

### Stems (optional)
- Optional install: `pip install -r requirements-stems.txt`
- Tab **Optional) Stems / Demucs** nutzen, um Drums/Bass/Other/Vocals zu exportieren

---

## RVC / Voice-Conversion (optional)

Dieses Repo bringt **keinen** kompletten RVC-Stack mit (zu groß/zu viele Varianten).
Der MVP kann aber eine vorhandene RVC-Installation ansteuern:

- Du trainierst/deployst deine Stimme mit einem RVC-Setup deiner Wahl.
- Du exportierst ein **Voice-Model** (z.B. `.pth`) und nutzt es in diesem MVP als Eingabe.

Siehe auch: `docs/rvc.md` (Anleitung/Platzhalter).

---

## Output

Die App schreibt Dateien nach:
`./outputs/` (wird automatisch angelegt)

---

## Nächste Schritte (wenn du “Suno-feel” willst)
- Song-Struktur (Intro/Verse/Hook) automatisch generieren und zusammenfügen
- Lyrics → Guide-Vocals (Alignment) automatisieren
- Bessere Loudness/Compression/Master-Presets
