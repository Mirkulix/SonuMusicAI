import os
import re
import ssl
import subprocess
from datetime import datetime
from pathlib import Path

# SSL-Verifikation deaktivieren (Firmen-Firewall blockt sonst HuggingFace-Downloads)
ssl._create_default_https_context = ssl._create_unverified_context
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["REQUESTS_CA_BUNDLE"] = ""

import httpx
from huggingface_hub.utils._http import set_client_factory

set_client_factory(lambda: httpx.Client(verify=False, timeout=httpx.Timeout(300.0), follow_redirects=True))

# Auch requests-Bibliothek patchen (wird von transformers genutzt)
import requests
_orig_request = requests.Session.request


def _patched_request(self, *args, **kwargs):
    kwargs.setdefault("verify", False)
    return _orig_request(self, *args, **kwargs)


requests.Session.request = _patched_request
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

import gradio as gr
from dotenv import load_dotenv
from pydub import AudioSegment

from pro.audio_utils import concat_with_crossfade, export_wav, lufs_normalize_wav, mix_two
from pro.llm_client import LLMConfig
from pro.musicgen_backend import MusicGenNotAvailable, generate_musicgen
from pro.pipeline import build_song_plan, plan_to_json, plan_to_markdown
from pro.project_store import create_project, get_project
from pro.fs_utils import copy_into


APP_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = APP_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(APP_DIR / ".env")  # optional


def _safe_slug(s: str, max_len: int = 60) -> str:
    s = s.strip().lower()
    s = re.sub(r"[^a-z0-9äöüß\-_\s]+", "", s)
    s = re.sub(r"\s+", "-", s)
    return s[:max_len].strip("-") or "prompt"


def _ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def generate_instrumental(prompt: str, duration_s: int, model_name: str):
    """
    Erzeugt Instrumental via MusicGen (AudioCraft), falls installiert.
    """
    try:
        import torch  # noqa: F401
        from audiocraft.models import MusicGen
    except Exception as e:
        return None, (
            "MusicGen ist in dieser Umgebung nicht verfügbar.\n\n"
            "Installiere optional:\n"
            "  pip install -r requirements-musicgen.txt\n\n"
            f"Fehlerdetails: {type(e).__name__}: {e}"
        )

    duration_s = int(max(4, min(duration_s, 30)))  # MVP-Limit
    slug = _safe_slug(prompt)
    out_path = OUTPUT_DIR / f"{_ts()}_musicgen_{model_name}_{slug}.wav"

    try:
        mg = MusicGen.get_pretrained(model_name)
        mg.set_generation_params(duration=duration_s)
        wav = mg.generate([prompt])[0].cpu()

        # audiocraft liefert Tensor; wir schreiben über soundfile
        import soundfile as sf

        # wav shape: (channels, samples)
        wav_np = wav.numpy().T
        sf.write(str(out_path), wav_np, mg.sample_rate)
        return str(out_path), f"Fertig: {out_path.name}"
    except Exception as e:
        return None, f"Generierung fehlgeschlagen: {type(e).__name__}: {e}"


def mix_audio(instrumental_path, vocal_path, instrumental_gain_db: float, vocal_gain_db: float):
    if not instrumental_path or not vocal_path:
        return None, "Bitte Instrumental und Vocal auswählen."

    mixed = mix_two(
        instrumental_path,
        vocal_path,
        instrumental_gain_db=float(instrumental_gain_db),
        vocal_gain_db=float(vocal_gain_db),
    )

    out_path = OUTPUT_DIR / f"{_ts()}_mix.wav"
    mixed.export(out_path, format="wav")
    return str(out_path), f"Fertig: {out_path.name}"


def run_rvc_command(
    input_audio,
    model_file,
    command_template: str,
):
    """
    Führt eine benutzerdefinierte RVC-CLI aus.
    Du gibst eine Command-Template-Zeile an, z.B.:

    python path/to/infer_cli.py --model "{model}" --input "{input}" --output "{output}"
    """
    if not input_audio or not model_file:
        return None, "Bitte Input-Audio und Voice-Model auswählen."
    if not command_template or "{input}" not in command_template or "{output}" not in command_template or "{model}" not in command_template:
        return None, (
            "Bitte ein gültiges Command-Template angeben, das {input}, {model} und {output} enthält.\n"
            'Beispiel: python infer_cli.py --model "{model}" --input "{input}" --output "{output}"'
        )

    out_path = OUTPUT_DIR / f"{_ts()}_rvc.wav"

    cmd = command_template.format(
        input=str(Path(input_audio)),
        model=str(Path(model_file)),
        output=str(out_path),
    )

    try:
        # Windows: via shell=True, damit Nutzer einfache Python-Aufrufe/Paths nutzen kann.
        completed = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if completed.returncode != 0:
            return None, (
                "RVC-Aufruf fehlgeschlagen.\n\n"
                f"Command:\n{cmd}\n\n"
                f"STDOUT:\n{completed.stdout[-4000:]}\n\n"
                f"STDERR:\n{completed.stderr[-4000:]}"
            )
        if not out_path.exists():
            return None, (
                "RVC lief ohne Fehlercode, aber Output-Datei wurde nicht gefunden.\n"
                f"Erwartet: {out_path}"
            )
        return str(out_path), f"Fertig: {out_path.name}"
    except Exception as e:
        return None, f"RVC-Aufruf fehlgeschlagen: {type(e).__name__}: {e}"


def run_demucs_command(input_audio: str, command_template: str):
    """
    Optional: Stems via Demucs (oder anderes Tool) über eine CLI.
    Template-Variablen: {input} {outdir}

    Beispiel:
      demucs "{input}" -o "{outdir}"
    """
    if not input_audio:
        return [], "Bitte Input-Audio auswählen."
    if not command_template or "{input}" not in command_template or "{outdir}" not in command_template:
        return [], 'Bitte gültiges Command-Template angeben, z.B.: demucs "{input}" -o "{outdir}"'

    outdir = OUTPUT_DIR / f"{_ts()}_stems"
    outdir.mkdir(parents=True, exist_ok=True)
    cmd = command_template.format(input=str(Path(input_audio)), outdir=str(outdir))
    try:
        completed = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if completed.returncode != 0:
            return [], (
                "Stems-Aufruf fehlgeschlagen.\n\n"
                f"Command:\n{cmd}\n\n"
                f"STDOUT:\n{completed.stdout[-4000:]}\n\n"
                f"STDERR:\n{completed.stderr[-4000:]}"
            )
        # Sammle alle WAV/MP3 aus dem Output-Ordner
        stems = [str(p) for p in sorted(outdir.glob("**/*")) if p.is_file() and p.suffix.lower() in (".wav", ".mp3", ".flac")]
        return stems, f"Fertig: {len(stems)} Dateien"
    except Exception as e:
        return [], f"Stems-Aufruf fehlgeschlagen: {type(e).__name__}: {e}"


def pro_make_plan(
    llm_provider: str,
    openai_base_url: str,
    llm_model: str,
    api_key: str,
    gemini_key: str,
    user_idea: str,
    language: str,
    genre: str,
    bpm: int,
    sections_csv: str,
    section_duration_s: int,
):
    cfg = LLMConfig.from_env()
    cfg.provider = (llm_provider or cfg.provider).strip().lower()
    if openai_base_url:
        cfg.openai_base_url = openai_base_url
    if llm_model:
        cfg.openai_model = llm_model
        cfg.gemini_model = llm_model

    sections = [s.strip() for s in (sections_csv or "").split(",") if s.strip()]
    if not sections:
        sections = None

    # Key: je nach Provider
    key_override = None
    base_override = None
    model_override = llm_model or None
    if cfg.provider in ("openai", "deepseek"):
        key_override = api_key or None
        base_override = openai_base_url or None
    elif cfg.provider == "gemini":
        key_override = gemini_key or None

    song = build_song_plan(
        cfg,
        user_prompt=user_idea,
        language=language,
        genre=genre,
        bpm=int(bpm),
        sections=sections,
        section_duration_s=int(section_duration_s),
        api_key_override=key_override,
        base_url_override=base_override,
        model_override=model_override,
    )

    md = plan_to_markdown(song)
    js = plan_to_json(song)
    return md, js


def pro_generate_segments(plan_json: str, base_style: str, model_name: str, candidates_per_section: int):
    import json

    data = json.loads(plan_json)
    title = data.get("title") or "Untitled"
    pr = create_project(OUTPUT_DIR, title)

    created = []
    logs = []

    for sec in data.get("sections", []):
        name = sec.get("name", "section")
        duration_s = int(sec.get("duration_s") or 12)
        prompt_add = sec.get("prompt_addition") or ""
        sec_prompt = " | ".join([p for p in [base_style.strip(), f"section: {name}", prompt_add.strip()] if p])

        for i in range(int(max(1, candidates_per_section))):
            out_wav = str(pr.root / "segments" / f"{name}_{i+1}.wav")
            try:
                p, msg = generate_musicgen(
                    sec_prompt,
                    duration_s=duration_s,
                    model_name=model_name,
                    out_wav=out_wav,
                )
                created.append(p)
                logs.append(f"[OK] {name} #{i+1}: {msg}")
            except MusicGenNotAvailable as e:
                return [], f"MusicGen nicht verfügbar:\n{e}"
            except Exception as e:
                logs.append(f"[FAIL] {name} #{i+1}: {type(e).__name__}: {e}")

    pr.save_meta({"title": title, "plan": data, "segments": created})
    return created, "\n".join(logs[-400:])


def pro_stitch_and_master(segment_wavs: list, crossfade_ms: int, target_lufs: float):
    if not segment_wavs:
        return None, "Keine Segmente ausgewählt."
    seg = concat_with_crossfade(segment_wavs, crossfade_ms=int(crossfade_ms))
    out_raw = str(OUTPUT_DIR / f"{_ts()}_song_raw.wav")
    export_wav(seg, out_raw)

    out_master = str(OUTPUT_DIR / f"{_ts()}_song_master.wav")
    out_master, info = lufs_normalize_wav(out_raw, out_master, target_lufs=float(target_lufs))
    return out_master, f"Fertig: {Path(out_master).name} ({info})"


def studio_create_project(project_name: str):
    name = (project_name or "").strip() or "New Song"
    pr = create_project(OUTPUT_DIR, name)
    return pr.project_id, f"Projekt erstellt: {pr.project_id}"


def studio_save_recording(project_id: str, recording_path: str, label: str):
    if not project_id:
        return None, "Bitte zuerst ein Projekt erstellen oder Project-ID eintragen."
    if not recording_path:
        return None, "Bitte eine Aufnahme machen (oder Datei hochladen)."
    pr = get_project(OUTPUT_DIR, project_id)
    rec_dir = pr.root / "recordings"
    safe_label = _safe_slug(label or "voice")
    dst = copy_into(recording_path, rec_dir, dst_name=f"{_ts()}_{safe_label}{Path(recording_path).suffix or '.wav'}")
    return dst, f"Gespeichert: {Path(dst).name}"


def studio_list_assets(project_id: str):
    if not project_id:
        return [], "Keine Project-ID."
    pr = get_project(OUTPUT_DIR, project_id)
    files = []
    for sub in ["recordings", "segments", "exports"]:
        p = pr.root / sub
        if p.exists():
            files.extend([str(x) for x in sorted(p.glob("**/*")) if x.is_file()])
    return files, f"{len(files)} Dateien im Projekt."

with gr.Blocks(title="suno-open-mvp") as demo:
    gr.Markdown("# suno-open-mvp (MVP)\nPrompt→Instrumental, optional Voice-Conversion, Mixdown.")

    with gr.Tab("STUDIO) Projekt + Aufnahme"):
        gr.Markdown(
            "Studio-V1: Projekt anlegen, Stimme aufnehmen (oder hochladen) und ins Projekt speichern.\n\n"
            "Hinweis: Eine vollständige Logic-DAW (Timeline, VST-Hosting etc.) ist ein eigenes Großprojekt. "
            "Wir bauen hier zuerst die **Generator+Recording+Export**-Studio-Workflows, damit du wirklich Songs "
            "von mehreren Minuten bauen und in Pro-Qualität weiterverarbeiten kannst."
        )
        project_name = gr.Textbox(label="Projektname", value="My Song")
        create_btn = gr.Button("Neues Projekt erstellen")
        project_id = gr.Textbox(label="Project-ID", interactive=True)
        proj_msg = gr.Textbox(label="Status", interactive=False)
        create_btn.click(studio_create_project, inputs=[project_name], outputs=[project_id, proj_msg])

        gr.Markdown("### Aufnahme")
        rec = gr.Audio(
            label="Stimme aufnehmen oder Datei hochladen",
            type="filepath",
            # sources wird je nach Gradio-Version unterstützt; wenn nicht, fällt es auf Default zurück.
            sources=["microphone", "upload"],
        )
        rec_label = gr.Textbox(label="Label (z.B. verse-take-1)", value="vocal-take")
        save_rec_btn = gr.Button("Aufnahme ins Projekt speichern")
        saved_rec = gr.Audio(label="Gespeicherte Datei", type="filepath")
        save_rec_msg = gr.Textbox(label="Status", interactive=False)
        save_rec_btn.click(
            studio_save_recording,
            inputs=[project_id, rec, rec_label],
            outputs=[saved_rec, save_rec_msg],
        )

        gr.Markdown("### Projekt-Dateien")
        list_btn = gr.Button("Projekt-Dateien aktualisieren")
        files = gr.Files(label="Projekt-Dateien")
        files_msg = gr.Textbox(label="Status", interactive=False)
        list_btn.click(studio_list_assets, inputs=[project_id], outputs=[files, files_msg])

    with gr.Tab("1) Instrumental (MusicGen)"):
        prompt = gr.Textbox(label="Prompt", placeholder="z.B. 'uplifting pop, 120 bpm, bright synths, clean drums'")
        duration = gr.Slider(4, 30, value=12, step=1, label="Dauer (Sekunden, MVP-Limit 30s)")
        model = gr.Dropdown(choices=["small", "medium", "melody"], value="small", label="MusicGen Modell")
        gen_btn = gr.Button("Instrumental generieren")
        gen_file = gr.Audio(label="Output", type="filepath")
        gen_msg = gr.Textbox(label="Status", interactive=False)
        gen_btn.click(generate_instrumental, inputs=[prompt, duration, model], outputs=[gen_file, gen_msg])

    with gr.Tab("PRO) Song Pipeline (LLM + Batch + Master)"):
        gr.Markdown(
            "Pro-Workflow: LLM erzeugt Song-Plan (Sections+Lyrics+Prompt-Additions) → "
            "MusicGen generiert pro Section mehrere Kandidaten → du wählst Segmente → Stitch+Master.\n\n"
            "Empfohlen: Keys in `.env` (siehe `.env.example`)."
        )

        with gr.Accordion("A) LLM Einstellungen", open=False):
            llm_provider = gr.Dropdown(
                choices=["openai", "deepseek", "gemini"],
                value=os.getenv("LLM_PROVIDER", "openai"),
                label="Provider",
            )
            llm_model = gr.Textbox(
                value=os.getenv("OPENAI_MODEL", "") or os.getenv("GEMINI_MODEL", ""),
                label="Model (optional Override)",
                placeholder="z.B. gpt-4o-mini / deepseek-chat / gemini-1.5-flash",
            )
            openai_base_url = gr.Textbox(
                value=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                label="OpenAI-kompatible Base URL (OpenAI/DeepSeek)",
            )
            api_key = gr.Textbox(label="API Key (OpenAI/DeepSeek) – optional", type="password")
            gemini_key = gr.Textbox(label="Gemini API Key – optional", type="password")

        user_idea = gr.Textbox(label="Song-Idee / Briefing", lines=3, placeholder="Was soll der Song transportieren?")
        language = gr.Dropdown(choices=["de", "en"], value="de", label="Lyrics Sprache")
        genre = gr.Textbox(value="modern pop", label="Genre")
        bpm = gr.Slider(60, 180, value=124, step=1, label="BPM")
        sections_csv = gr.Textbox(
            value="intro, verse, pre-chorus, chorus, verse2, chorus2, outro",
            label="Sections (CSV)",
        )
        section_duration_s = gr.Slider(6, 60, value=20, step=1, label="Section Dauer (Sekunden)")
        plan_btn = gr.Button("1) Song-Plan per LLM erstellen")
        plan_md = gr.Markdown()
        plan_json_box = gr.Textbox(label="Plan JSON (für nächsten Schritt)", lines=12)

        plan_btn.click(
            pro_make_plan,
            inputs=[
                llm_provider,
                openai_base_url,
                llm_model,
                api_key,
                gemini_key,
                user_idea,
                language,
                genre,
                bpm,
                sections_csv,
                section_duration_s,
            ],
            outputs=[plan_md, plan_json_box],
        )

        gr.Markdown("### B) Segment-Generierung (MusicGen)")
        base_style = gr.Textbox(
            label="Base Style Prompt (kurz & konkret)",
            value="radio-ready, wide stereo, punchy drums, clean bass, modern mix",
        )
        pro_model = gr.Dropdown(choices=["small", "medium", "melody"], value="small", label="MusicGen Modell")
        candidates = gr.Slider(1, 8, value=3, step=1, label="Kandidaten pro Section")
        gen_segments_btn = gr.Button("2) Segmente generieren (Batch)")
        segment_files = gr.Files(label="Erzeugte Segment-WAVs")
        segment_log = gr.Textbox(label="Logs", lines=10, interactive=False)

        gen_segments_btn.click(
            pro_generate_segments,
            inputs=[plan_json_box, base_style, pro_model, candidates],
            outputs=[segment_files, segment_log],
        )

        gr.Markdown("### C) Stitch + Master")
        crossfade_ms = gr.Slider(0, 1000, value=120, step=10, label="Crossfade (ms)")
        target_lufs = gr.Slider(-20, -8, value=-14, step=0.5, label="Target Loudness (LUFS)")
        stitch_btn = gr.Button("3) Song stitch + master")
        master_out = gr.Audio(label="Master Output", type="filepath")
        master_msg = gr.Textbox(label="Status", interactive=False)
        stitch_btn.click(
            pro_stitch_and_master,
            inputs=[segment_files, crossfade_ms, target_lufs],
            outputs=[master_out, master_msg],
        )

    with gr.Tab("2) Voice Conversion (RVC – optional)"):
        gr.Markdown(
            "Du brauchst ein externes RVC/So-VITS-SVC Setup.\n\n"
            "Hier kannst du eine **Command-Template-Zeile** angeben, die dann ausgeführt wird.\n"
            "Template-Variablen: `{input}` `{model}` `{output}`"
        )
        rvc_input = gr.Audio(label="Input (Guide-Vocal)", type="filepath")
        rvc_model = gr.File(label="Voice-Model (.pth o.ä.)", file_types=[".pth", ".pt", ".onnx", ".zip"])
        rvc_cmd = gr.Textbox(
            label="RVC Command Template",
            placeholder='python path/to/infer_cli.py --model "{model}" --input "{input}" --output "{output}"',
        )
        rvc_btn = gr.Button("Voice Conversion ausführen")
        rvc_out = gr.Audio(label="Output (deine Stimme)", type="filepath")
        rvc_msg = gr.Textbox(label="Status/Logs", interactive=False, lines=8)
        rvc_btn.click(run_rvc_command, inputs=[rvc_input, rvc_model, rvc_cmd], outputs=[rvc_out, rvc_msg])

    with gr.Tab("3) Mixdown"):
        mix_instr = gr.Audio(label="Instrumental", type="filepath")
        mix_voc = gr.Audio(label="Vocal", type="filepath")
        mix_instr_gain = gr.Slider(-12, 12, value=0, step=0.5, label="Instrumental Gain (dB)")
        mix_voc_gain = gr.Slider(-12, 12, value=0, step=0.5, label="Vocal Gain (dB)")
        mix_btn = gr.Button("Mix erstellen")
        mix_out = gr.Audio(label="Mix Output", type="filepath")
        mix_msg = gr.Textbox(label="Status", interactive=False)
        mix_btn.click(
            mix_audio,
            inputs=[mix_instr, mix_voc, mix_instr_gain, mix_voc_gain],
            outputs=[mix_out, mix_msg],
        )

    with gr.Tab("Optional) Stems / Demucs"):
        gr.Markdown(
            "Optional: Stem-Separation (z.B. Demucs). "
            "Installiere optional: `pip install -r requirements-stems.txt`.\n\n"
            "Oder nutze ein vorhandenes Setup über einen CLI-Command."
        )
        stems_in = gr.Audio(label="Input Song (wav/mp3)", type="filepath")
        stems_cmd = gr.Textbox(label="Stems Command Template", value='demucs "{input}" -o "{outdir}"')
        stems_btn = gr.Button("Stems erzeugen")
        stems_files = gr.Files(label="Stems Output")
        stems_msg = gr.Textbox(label="Status/Logs", lines=8, interactive=False)
        stems_btn.click(run_demucs_command, inputs=[stems_in, stems_cmd], outputs=[stems_files, stems_msg])


if __name__ == "__main__":
    demo.launch(server_name="localhost")
