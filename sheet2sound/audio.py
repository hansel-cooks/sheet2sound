"""Stage 3: MIDI compilation (pretty_midi) and audio rendering.

FluidSynth with a General MIDI SoundFont is used when both are present under tools/;
otherwise a pure-Python additive piano-like synthesizer renders the same MIDI.
"""
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf

from . import config as C

SR = 44100


def tokens_to_midi(tokens, tempo=C.DEFAULT_TEMPO, time_sig=C.DEFAULT_TIME_SIG, program=0):
    pm = pretty_midi.PrettyMIDI(initial_tempo=float(tempo))
    pm.time_signature_changes.append(pretty_midi.TimeSignature(time_sig[0], time_sig[1], 0))
    inst = pretty_midi.Instrument(program=program, name="Sheet2Sound")
    sec_per_beat = 60.0 / tempo
    t = 0.0
    for tok in tokens:
        dur = tok["beats"] * sec_per_beat
        if tok["type"] == "note":
            inst.notes.append(pretty_midi.Note(velocity=90, pitch=int(np.clip(tok["midi"], 0, 127)),
                                               start=t, end=t + dur * 0.95))
        t += dur
    pm.instruments.append(inst)
    return pm


def find_fluidsynth():
    exe = shutil.which("fluidsynth")
    if exe is None:
        hits = sorted(C.TOOLS.glob("fluidsynth*/**/fluidsynth.exe"))
        exe = str(hits[0]) if hits else None
    sf2 = sorted(C.TOOLS.glob("soundfonts/*.sf2"))
    return exe, (str(sf2[0]) if sf2 else None)


def render_fluidsynth(midi_path, wav_path):
    exe, sf2 = find_fluidsynth()
    if not exe or not sf2:
        return False
    try:
        wav_path, midi_path = Path(wav_path).resolve(), Path(midi_path).resolve()
        subprocess.run([exe, "-ni", "-q", "-g", "0.8", "-r", str(SR), "-F", str(wav_path), sf2, str(midi_path)],
                       check=True, capture_output=True, timeout=120, cwd=str(Path(exe).parent))
        return Path(wav_path).exists() and Path(wav_path).stat().st_size > 1000
    except (subprocess.SubprocessError, OSError):
        return False


def render_python(pm):
    """Additive synthesis: 6 harmonics with frequency-dependent exponential decay and a short
    attack/release, which gives a plucked/piano-like timbre without any external binary."""
    end = pm.get_end_time() + 1.0
    out = np.zeros(int(end * SR) + 1, np.float32)
    for inst in pm.instruments:
        for n in inst.notes:
            f0 = pretty_midi.note_number_to_hz(n.pitch)
            dur = n.end - n.start + 0.4
            t = np.arange(int(dur * SR)) / SR
            wave = np.zeros_like(t)
            for k, amp in enumerate([1.0, 0.5, 0.3, 0.18, 0.1, 0.06], start=1):
                if f0 * k > SR / 2:
                    break
                wave += amp * np.exp(-t * (1.2 + 0.8 * k)) * np.sin(2 * np.pi * f0 * k * t)
            env = np.minimum(1.0, t / 0.005)
            rel_start = n.end - n.start
            env *= np.where(t > rel_start, np.exp(-(t - rel_start) / 0.08), 1.0)
            s = int(n.start * SR)
            seg = (wave * env * n.velocity / 127.0).astype(np.float32)
            out[s:s + len(seg)] += seg[: len(out) - s]
    peak = np.abs(out).max()
    return out / peak * 0.8 if peak > 0 else out


def render(tokens, out_dir, tempo=C.DEFAULT_TEMPO, stem="sheet2sound"):
    """Write MIDI and WAV; return (midi_path, wav_path, renderer_name)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pm = tokens_to_midi(tokens, tempo)
    midi_path = out_dir / f"{stem}.mid"
    wav_path = out_dir / f"{stem}.wav"
    pm.write(str(midi_path))
    if not any(inst.notes for inst in pm.instruments):
        sf.write(str(wav_path), np.zeros(SR // 2, np.float32), SR)
        return midi_path, wav_path, "silent"
    if render_fluidsynth(midi_path, wav_path):
        return midi_path, wav_path, "fluidsynth"
    sf.write(str(wav_path), render_python(pm), SR)
    return midi_path, wav_path, "python-additive"
