"""Fork additions: contact sheets and WhisperX speaker diarization."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import config
import local_whisperx
from frames import build_contact_sheets
from transcribe import format_transcript, normalize_segments

WATCH = Path(__file__).resolve().parent.parent / "skills" / "watch" / "scripts" / "watch.py"


def _watch(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(WATCH), *args], capture_output=True, text=True, env=dict(os.environ))


def _frames(tmp_path: Path, count: int) -> list[dict]:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
                    "-i", "testsrc2=size=320x180:rate=1", "-t", str(count), str(tmp_path / "f_%03d.jpg")], check=True)
    return [{"path": str(p), "timestamp_seconds": float(i)} for i, p in enumerate(sorted(tmp_path.glob("f_*.jpg")))]


def test_contact_sheets_chunk_and_cover_all_frames(tmp_path):
    sheets = build_contact_sheets(_frames(tmp_path, 35), tmp_path / "out", aspect=16 / 9)
    assert [s["frame_count"] for s in sheets] == [30, 5]
    assert [s["grid"] for s in sheets] == ["6x5", "5x1"]
    assert sheets[1]["start_seconds"] == 30.0 and sheets[1]["end_seconds"] == 34.0
    assert all(Path(s["path"]).is_file() for s in sheets)
    assert not list((tmp_path / "out").glob("*.ffconcat"))


def test_contact_sheet_flag_reports_sheets(cut_clip):
    proc = _watch(str(cut_clip), "--no-whisper", "--contact-sheet")
    assert proc.returncode == 0, proc.stderr
    assert "## Contact sheets" in proc.stdout
    paths = re.findall(r"- `([^`]+contact-sheet-\d+\.jpg)`", proc.stdout)
    assert paths and all(Path(p).is_file() for p in paths)


def test_no_contact_sheet_by_default(cut_clip):
    proc = _watch(str(cut_clip), "--no-whisper")
    assert proc.returncode == 0, proc.stderr
    assert "## Contact sheets" not in proc.stdout


def test_speaker_labels_survive_normalize_and_format():
    segments = normalize_segments({"segments": [
        {"start": 0.0, "end": 1.0, "text": " hi ", "speaker": "SPEAKER_00"},
        {"start": 65.0, "end": 66.0, "text": "hello"},
    ]})
    assert segments[0]["speaker"] == "SPEAKER_00" and "speaker" not in segments[1]
    assert format_transcript(segments) == "[00:00] SPEAKER_00: hi\n[01:05] hello"


def test_diarize_command_keeps_token_out_of_argv(tmp_path):
    cfg = local_whisperx.settings(config.get_config(backend_override="whisperx"))
    cmd = local_whisperx.command(Path("/x/whisperx"), tmp_path / "a.mp3", tmp_path, cfg, diarize=True, speakers=2)
    assert "--diarize" in cmd and cmd[cmd.index("--min_speakers") + 1] == "2"
    assert cmd[cmd.index("--diarize_model") + 1] == local_whisperx.DIARIZE_MODEL
    assert "--hf_token" not in cmd and "--no_align" not in cmd
    assert local_whisperx.child_env("secret")["HF_TOKEN"] == "secret"
    plain = local_whisperx.command(Path("/x/whisperx"), tmp_path / "a.mp3", tmp_path, cfg)
    assert "--diarize" not in plain and "--no_align" in plain


def test_diarize_without_token_fails_clearly(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    exe = tmp_path / "venv" / "bin" / "whisperx"
    exe.parent.mkdir(parents=True)
    exe.write_text("#!/bin/sh\n")
    (tmp_path / "venv" / ".deps-ok").write_text("3.8.6")
    config.write_settings({"WATCH_WHISPERX_BIN": str(exe)})
    with pytest.raises(SystemExit, match="HF_TOKEN"):
        local_whisperx.transcribe_audio(tmp_path / "a.mp3", diarize=True)


def test_hf_token_read_from_config(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    config.write_settings({"HF_TOKEN": "from-file"})
    assert local_whisperx.load_hf_token() == "from-file"


@pytest.mark.parametrize("args", [["--diarize", "--no-whisper"], ["--diarize", "--whisper", "groq"],
                                  ["--speakers", "2"], ["--diarize", "--speakers", "0"]])
def test_diarize_flag_conflicts(cut_clip, args):
    proc = _watch(str(cut_clip), *args)
    assert proc.returncode == 2 and "error:" in proc.stderr
