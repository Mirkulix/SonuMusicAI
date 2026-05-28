# RVC / Voice Conversion (Kurz-Anleitung)

Dieses Projekt ruft RVC **nicht** direkt als Python-Library auf, sondern über eine **CLI**, weil es viele RVC-Forks gibt.

## Grundidee

1) Du hast ein **Guide-Vocal** (WAV/MP3) – z.B. selbst eingesungen.
2) Du hast ein trainiertes **Voice-Model** (z.B. `.pth`).
3) Du gibst in der App einen Command an, der `{input}` `{model}` `{output}` nutzt.

Beispiel (muss an dein RVC-Setup angepasst werden):
```text
python path/to/infer_cli.py --model "{model}" --input "{input}" --output "{output}"
```

## Training deiner Stimme (Faustregeln)

- 10–30 Minuten saubere Aufnahmen = “geht schon”
- 1–3 Stunden = deutlich besser
- möglichst wenig Hall/Rauschen, keine Musik im Hintergrund

## Tipp: Erst ohne Training testen

Wenn du schon ein bestehendes (legales) Test-Voice-Model hast, kannst du damit erst mal die Pipeline prüfen.

