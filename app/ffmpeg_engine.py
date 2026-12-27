from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional


VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".m4v", ".ts", ".mts", ".webm"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}


def natural_sort_key(name: str):
    """Sort seg001.mp4, seg002.mp4, ..., seg010.mp4, seg100.mp4 in natural numeric order."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", name)]


def parse_fps(rate_str: str) -> float:
    if not rate_str or rate_str in ("0/0", "N/A"):
        return 30.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            d = float(den)
            return round(float(num) / d, 3) if d != 0 else 30.0
        except ValueError:
            return 30.0
    try:
        return round(float(rate_str), 3)
    except ValueError:
        return 30.0


def probe_media(file_path: Path) -> dict:
    """Inspect video/audio streams using ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(file_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)

    fmt = data.get("format", {})
    streams = data.get("streams", [])

    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration = float(fmt.get("duration") or 0.0)
    if duration <= 0 and v_stream and v_stream.get("duration"):
        try:
            duration = float(v_stream["duration"])
        except ValueError:
            duration = 0.0

    # Check rotation metadata (common on smartphone vertical videos)
    rotation = 0
    if v_stream:
        tags = v_stream.get("tags") or {}
        if "rotate" in tags:
            try:
                rotation = int(tags["rotate"])
            except ValueError:
                rotation = 0
        for sd in v_stream.get("side_data_list") or []:
            if "rotation" in sd:
                try:
                    rotation = int(sd["rotation"])
                except ValueError:
                    pass

    raw_w = int(v_stream.get("width", 0)) if v_stream else 0
    raw_h = int(v_stream.get("height", 0)) if v_stream else 0
    if abs(rotation) in (90, 270):
        disp_w, disp_h = raw_h, raw_w
    else:
        disp_w, disp_h = raw_w, raw_h

    fps = parse_fps(v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate", "30/1")) if v_stream else 0.0
    if fps <= 0 and v_stream:
        fps = parse_fps(v_stream.get("r_frame_rate", "30/1"))

    return {
        "name": file_path.name,
        "size_bytes": file_path.stat().st_size if file_path.exists() else 0,
        "duration": round(duration, 3),
        "has_video": v_stream is not None,
        "has_audio": a_stream is not None,
        "video_codec": v_stream.get("codec_name", "") if v_stream else "",
        "video_profile": v_stream.get("profile", "") if v_stream else "",
        "pix_fmt": v_stream.get("pix_fmt", "") if v_stream else "",
        "width": disp_w,
        "height": disp_h,
        "raw_width": raw_w,
        "raw_height": raw_h,
        "rotation": rotation,
        "fps": fps,
        "audio_codec": a_stream.get("codec_name", "") if a_stream else "",
        "audio_sample_rate": int(a_stream.get("sample_rate") or 0) if a_stream else 0,
        "audio_channels": int(a_stream.get("channels") or 0) if a_stream else 0,
    }


def generate_thumbnail(video_path: Path, thumb_path: Path, seek_sec: Optional[float] = None) -> Path:
    """Create a lightweight JPEG thumbnail cached on disk using fast keyframe-only decode."""
    thumb_path.parent.mkdir(parents=True, exist_ok=True)
    if thumb_path.exists() and thumb_path.stat().st_size > 0 and thumb_path.stat().st_mtime >= video_path.stat().st_mtime:
        return thumb_path

    tmp_path = thumb_path.with_name(f".{thumb_path.stem}.{os.getpid()}.{id(thumb_path)}.tmp.jpg")
    ss = "0.5" if seek_sec is None else f"{max(0.0, seek_sec):.2f}"
    # Keyframe-only + single-thread decode is ~5-10x faster on 4K files and keeps NAS CPU responsive.
    cmd = [
        "ffmpeg",
        "-y",
        "-nostdin",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-noaccurate_seek",
        "-ss",
        ss,
        "-skip_frame",
        "nokey",
        "-i",
        str(video_path),
        "-vframes",
        "1",
        "-vf",
        "scale=240:-2",
        "-q:v",
        "7",
        str(tmp_path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not tmp_path.exists() or tmp_path.stat().st_size == 0:
            # Fallback to frame 0 for very short or non-standard clips
            cmd_fallback = [
                "ffmpeg",
                "-y",
                "-nostdin",
                "-loglevel",
                "error",
                "-threads",
                "1",
                "-i",
                str(video_path),
                "-vframes",
                "1",
                "-vf",
                "scale=240:-2",
                "-q:v",
                "7",
                str(tmp_path),
            ]
            subprocess.run(cmd_fallback, capture_output=True, text=True, check=False)
        if tmp_path.exists() and tmp_path.stat().st_size > 0:
            os.replace(tmp_path, thumb_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return thumb_path


def determine_base_spec(clips_meta: list[dict]) -> dict:
    """
    Pick the dominant/primary video spec to use as the lossless reference.
    Prefers the most frequent (codec, width, height, fps_bucket, pix_fmt) combination,
    breaking ties by longer total duration so main camera clips stay 100% stream-copied.
    """
    valid = [c for c in clips_meta if c.get("has_video")]
    if not valid:
        return {
            "video_codec": "h264",
            "width": 1920,
            "height": 1080,
            "fps": 30.0,
            "pix_fmt": "yuv420p",
        }

    buckets: dict[tuple, dict] = {}
    for c in valid:
        fps_bucket = round(c["fps"])
        key = (c["video_codec"], c["width"], c["height"], fps_bucket, c["pix_fmt"])
        if key not in buckets:
            buckets[key] = {"count": 0, "duration": 0.0, "sample": c}
        buckets[key]["count"] += 1
        buckets[key]["duration"] += c.get("duration", 0.0)

    best = max(buckets.values(), key=lambda b: (b["count"], b["duration"]))["sample"]
    return {
        "video_codec": best["video_codec"] or "h264",
        "width": best["width"] or 1920,
        "height": best["height"] or 1080,
        "fps": best["fps"] or 30.0,
        "pix_fmt": best["pix_fmt"] or "yuv420p",
    }


def is_clip_compatible(meta: dict, base: dict) -> tuple[bool, list[str]]:
    """Return whether a clip can be stream-copied directly with base spec, plus mismatch reasons."""
    reasons = []
    if meta.get("video_codec") != base.get("video_codec"):
        reasons.append(f"コーデック({meta.get('video_codec')}→{base.get('video_codec')})")
    if meta.get("width") != base.get("width") or meta.get("height") != base.get("height"):
        reasons.append(f"解像度({meta.get('width')}x{meta.get('height')}→{base.get('width')}x{base.get('height')})")
    if abs(float(meta.get("fps", 0)) - float(base.get("fps", 0))) > 0.6:
        reasons.append(f"FPS({meta.get('fps')}→{base.get('fps')})")
    if meta.get("pix_fmt") != base.get("pix_fmt"):
        reasons.append(f"色形式({meta.get('pix_fmt')}→{base.get('pix_fmt')})")
    if abs(int(meta.get("rotation", 0))) in (90, 270):
        reasons.append("回転メタデータ補正")
    return len(reasons) == 0, reasons


@dataclass
class SegmentRequest:
    file_path: Path
    in_sec: float
    out_sec: float
    trim_mode: str = "copy"  # "copy" (lossless keyframe) | "exact" (frame-accurate re-encode)
    meta: dict = field(default_factory=dict)


@dataclass
class BgmTrackRequest:
    bgm_path: Path
    start_sec: float = 0.0
    duration_sec: Optional[float] = None
    source_offset_sec: float = 0.0
    volume: float = 0.25
    fade_in_sec: float = 0.5
    fade_out_sec: float = 2.0
    loop: bool = False


@dataclass
class ExportRequest:
    segments: list[SegmentRequest]
    output_path: Path
    audio_mode: str = "mix"  # "orig_only" | "mix" | "bgm_only"
    bgm_path: Optional[Path] = None
    bgm_tracks: list[BgmTrackRequest] = field(default_factory=list)
    orig_volume: float = 1.0
    bgm_volume: float = 0.25
    bgm_loop: bool = True
    fade_in_sec: float = 0.5
    fade_out_sec: float = 3.0
    vertical_fill: str = "black"  # "black" | "blur"
    base_spec: Optional[dict] = None


def _run_cmd(cmd: list[str], step_label: str) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        err_tail = "\n".join(proc.stderr.splitlines()[-20:])
        raise RuntimeError(f"FFmpeg失敗 ({step_label}):\n{err_tail}")


def _video_encoder_args(base_spec: dict) -> list[str]:
    """Build visually lossless encoding args matching the base stream codec so concat -c:v copy succeeds."""
    codec = (base_spec.get("video_codec") or "h264").lower()
    pix_fmt = base_spec.get("pix_fmt") or "yuv420p"
    fps = base_spec.get("fps") or 30.0

    # Ensure supported pixel format
    if pix_fmt not in ("yuv420p", "yuv420p10le", "yuv422p", "yuv422p10le", "yuv444p"):
        pix_fmt = "yuv420p"

    if codec in ("hevc", "h265"):
        return [
            "-c:v",
            "libx265",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-tag:v",
            "hvc1",
            "-pix_fmt",
            pix_fmt,
            "-r",
            f"{fps:.3f}",
        ]

    # Default to H.264 visually lossless (CRF 16)
    return [
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p" if pix_fmt == "yuv420p10le" else pix_fmt,
        "-r",
        f"{fps:.3f}",
    ]


def _scale_filter(width: int, height: int, vertical_fill: str) -> str:
    """Scale and fit any resolution/orientation cleanly into target WxH."""
    if vertical_fill == "blur":
        return (
            f"split[bg][fg];"
            f"[bg]scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},boxblur=20:5[bgb];"
            f"[fg]scale={width}:{height}:force_original_aspect_ratio=decrease[fgs];"
            f"[bgb][fgs]overlay=(W-w)/2:(H-h)/2,setsar=1"
        )
    return (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1"
    )


def _is_full_clip(seg: SegmentRequest) -> bool:
    dur = float(seg.meta.get("duration") or 0.0)
    return seg.in_sec <= 0.05 and (dur <= 0 or seg.out_sec >= dur - 0.05)


def run_export_pipeline(
    req: ExportRequest,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> dict:
    """
    Execute smart lossless video concatenation, trimming, and BGM mixing.
    - Compatible clips without exact-reencode trim are 100% video stream-copied (-c:v copy).
    - Missing audio tracks (e.g. Muse 3-second photo clips) are safely padded with silence
      to match the exact segment video duration, preventing A/V drift or concat failure.
    - Final output includes +faststart for smooth YouTube upload and web playback.
    """
    def report(pct: int, msg: str):
        if progress_cb:
            progress_cb(pct, msg)

    if not req.segments:
        raise ValueError("結合するクリップが1つも選択されていません。")

    resolved_bgm_tracks: list[BgmTrackRequest] = list(req.bgm_tracks or [])
    if not resolved_bgm_tracks and req.bgm_path:
        resolved_bgm_tracks = [
            BgmTrackRequest(
                bgm_path=req.bgm_path,
                start_sec=0.0,
                duration_sec=None,
                source_offset_sec=0.0,
                volume=req.bgm_volume,
                fade_in_sec=req.fade_in_sec,
                fade_out_sec=req.fade_out_sec,
                loop=req.bgm_loop,
            )
        ]

    if req.audio_mode in ("mix", "bgm_only"):
        if not resolved_bgm_tracks or any(not t.bgm_path or not t.bgm_path.exists() for t in resolved_bgm_tracks):
            raise ValueError("BGMモードが選択されていますが、BGMファイルが見つかりません。")

    report(2, "クリップの仕様を解析中...")
    for seg in req.segments:
        if not seg.meta:
            seg.meta = probe_media(seg.file_path)

    base = req.base_spec or determine_base_spec([s.meta for s in req.segments])
    target_w = int(base["width"])
    target_h = int(base["height"])

    # Fast-path check: all clips compatible, all untrimmed, all have identical audio (or all no audio),
    # and audio_mode == "orig_only" => pure single-pass zero-reencode concat!
    all_compatible = all(is_clip_compatible(s.meta, base)[0] for s in req.segments)
    all_full = all(_is_full_clip(s) for s in req.segments)
    audio_sigs = {
        (s.meta.get("has_audio"), s.meta.get("audio_codec"), s.meta.get("audio_sample_rate"), s.meta.get("audio_channels"))
        for s in req.segments
    }

    req.output_path.parent.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="travel_join_"))

    copied_count = 0
    normalized_count = 0

    try:
        if all_compatible and all_full and len(audio_sigs) == 1 and req.audio_mode == "orig_only":
            report(30, "全クリップ同一形式のため完全無劣化で直接結合中...")
            concat_list = work_dir / "concat.txt"
            lines = []
            for seg in req.segments:
                escaped = str(seg.file_path.resolve()).replace("'", "'\\''")
                lines.append(f"file '{escaped}'")
            concat_list.write_text("\n".join(lines), encoding="utf-8")

            cmd = [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(req.output_path),
            ]
            _run_cmd(cmd, "完全無劣化結合")
            copied_count = len(req.segments)
            report(100, "完全無劣化で書き出し完了しました！")
            out_meta = probe_media(req.output_path)
            return {
                "output_path": str(req.output_path),
                "duration": out_meta["duration"],
                "size_bytes": out_meta["size_bytes"],
                "copied_clips": copied_count,
                "normalized_clips": normalized_count,
                "mode": "pure_lossless_direct",
            }

        # Stage 1: Prepare each segment (video stream-copied whenever possible)
        prepared_segments: list[Path] = []
        total_segs = len(req.segments)
        need_orig_audio = req.audio_mode in ("orig_only", "mix")

        for idx, seg in enumerate(req.segments):
            pct = 5 + int((idx / max(1, total_segs)) * 65)
            compatible, reasons = is_clip_compatible(seg.meta, base)
            full_clip = _is_full_clip(seg)
            use_video_copy = compatible and (full_clip or seg.trim_mode == "copy")

            seg_out = work_dir / f"seg_{idx:04d}.mp4"
            in_sec = max(0.0, float(seg.in_sec))
            out_sec = max(in_sec + 0.1, float(seg.out_sec))

            if use_video_copy:
                copied_count += 1
                report(pct, f"[{idx + 1}/{total_segs}] 無劣化コピー処理中: {seg.file_path.name}")
                has_audio = bool(seg.meta.get("has_audio"))

                if not need_orig_audio:
                    # Video-only lossless copy (BGM will replace audio in Stage 3)
                    cmd = ["ffmpeg", "-y"]
                    if not full_clip:
                        cmd += ["-ss", f"{in_sec:.3f}", "-to", f"{out_sec:.3f}"]
                    cmd += [
                        "-i",
                        str(seg.file_path),
                        "-map",
                        "0:v:0",
                        "-c:v",
                        "copy",
                        "-an",
                        "-avoid_negative_ts",
                        "make_zero",
                        str(seg_out),
                    ]
                    _run_cmd(cmd, f"無劣化切り出し {seg.file_path.name}")
                elif has_audio:
                    # Keep video 100% lossless; normalize audio to uniform 48kHz stereo AAC so concat never breaks
                    cmd = ["ffmpeg", "-y"]
                    if not full_clip:
                        cmd += ["-ss", f"{in_sec:.3f}", "-to", f"{out_sec:.3f}"]
                    cmd += [
                        "-i",
                        str(seg.file_path),
                        "-map",
                        "0:v:0",
                        "-map",
                        "0:a:0",
                        "-c:v",
                        "copy",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "256k",
                        "-ar",
                        "48000",
                        "-ac",
                        "2",
                        "-avoid_negative_ts",
                        "make_zero",
                        str(seg_out),
                    ]
                    _run_cmd(cmd, f"無劣化コピー+音声統一 {seg.file_path.name}")
                else:
                    # Silent clip (e.g. Muse 3-second photo video without audio track):
                    # Copy video losslessly first, then mux matching silent stereo AAC track.
                    tmp_v = work_dir / f"seg_{idx:04d}_v.mp4"
                    cmd_v = ["ffmpeg", "-y"]
                    if not full_clip:
                        cmd_v += ["-ss", f"{in_sec:.3f}", "-to", f"{out_sec:.3f}"]
                    cmd_v += [
                        "-i",
                        str(seg.file_path),
                        "-map",
                        "0:v:0",
                        "-c:v",
                        "copy",
                        "-an",
                        "-avoid_negative_ts",
                        "make_zero",
                        str(tmp_v),
                    ]
                    _run_cmd(cmd_v, f"無音クリップ映像コピー {seg.file_path.name}")
                    v_dur = max(0.1, probe_media(tmp_v)["duration"])
                    cmd_mux = [
                        "ffmpeg",
                        "-y",
                        "-i",
                        str(tmp_v),
                        "-f",
                        "lavfi",
                        "-t",
                        f"{v_dur:.3f}",
                        "-i",
                        "anullsrc=channel_layout=stereo:sample_rate=48000",
                        "-map",
                        "0:v:0",
                        "-map",
                        "1:a:0",
                        "-c:v",
                        "copy",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "192k",
                        "-shortest",
                        str(seg_out),
                    ]
                    _run_cmd(cmd_mux, f"無音トラック付与 {seg.file_path.name}")
            else:
                normalized_count += 1
                reason_txt = "フレーム正確カット" if compatible else ", ".join(reasons)
                report(pct, f"[{idx + 1}/{total_segs}] 高画質統一中 ({reason_txt}): {seg.file_path.name}")
                has_audio = bool(seg.meta.get("has_audio"))
                vf = _scale_filter(target_w, target_h, req.vertical_fill)
                v_enc = _video_encoder_args(base)

                clip_len = max(0.1, out_sec - in_sec) if not full_clip else max(0.1, float(seg.meta.get("duration") or 1.0))

                if not need_orig_audio:
                    cmd = ["ffmpeg", "-y"]
                    if not full_clip:
                        cmd += ["-ss", f"{in_sec:.3f}", "-t", f"{clip_len:.3f}"]
                    cmd += ["-i", str(seg.file_path)]
                    if req.vertical_fill == "blur":
                        cmd += ["-filter_complex", f"[0:v]{vf}[vout]", "-map", "[vout]"]
                    else:
                        cmd += ["-vf", vf, "-map", "0:v:0"]
                    cmd += v_enc + ["-an", str(seg_out)]
                    _run_cmd(cmd, f"高画質統一(映像のみ) {seg.file_path.name}")
                elif has_audio:
                    cmd = ["ffmpeg", "-y"]
                    if not full_clip:
                        cmd += ["-ss", f"{in_sec:.3f}", "-t", f"{clip_len:.3f}"]
                    cmd += ["-i", str(seg.file_path)]
                    if req.vertical_fill == "blur":
                        cmd += ["-filter_complex", f"[0:v]{vf}[vout]", "-map", "[vout]", "-map", "0:a:0"]
                    else:
                        cmd += ["-vf", vf, "-map", "0:v:0", "-map", "0:a:0"]
                    cmd += v_enc + ["-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2", str(seg_out)]
                    _run_cmd(cmd, f"高画質統一 {seg.file_path.name}")
                else:
                    cmd = ["ffmpeg", "-y"]
                    if not full_clip:
                        cmd += ["-ss", f"{in_sec:.3f}", "-t", f"{clip_len:.3f}"]
                    cmd += [
                        "-i",
                        str(seg.file_path),
                        "-f",
                        "lavfi",
                        "-t",
                        f"{clip_len:.3f}",
                        "-i",
                        "anullsrc=channel_layout=stereo:sample_rate=48000",
                    ]
                    if req.vertical_fill == "blur":
                        cmd += ["-filter_complex", f"[0:v]{vf}[vout]", "-map", "[vout]", "-map", "1:a:0"]
                    else:
                        cmd += ["-vf", vf, "-map", "0:v:0", "-map", "1:a:0"]
                    cmd += v_enc + ["-c:a", "aac", "-b:a", "192k", "-shortest", str(seg_out)]
                    _run_cmd(cmd, f"高画質統一+無音付与 {seg.file_path.name}")

            prepared_segments.append(seg_out)

        # Stage 2: Lossless concat of all prepared segments
        report(75, "全クリップを無劣化結合中...")
        concat_list = work_dir / "concat.txt"
        concat_list.write_text(
            "\n".join(f"file '{str(p.resolve()).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'" for p in prepared_segments),
            encoding="utf-8",
        )

        if req.audio_mode == "orig_only":
            cmd_concat = [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(req.output_path),
            ]
            _run_cmd(cmd_concat, "最終結合(元音声のみ)")
        else:
            merged_path = work_dir / "merged_concat.mp4"
            cmd_concat = [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c",
                "copy",
                str(merged_path),
            ]
            _run_cmd(cmd_concat, "中間無劣化結合")

            # Stage 3: Mix or replace audio with single/multi BGM tracks while keeping video 100% lossless (-c:v copy)
            report(88, "BGMを合成しYouTube用MP4へ書き出し中...")
            total_dur = max(0.2, probe_media(merged_path)["duration"])

            bgm_input_args: list[str] = []
            filter_parts: list[str] = []
            bgm_pads: list[str] = []

            for t_idx, track in enumerate(resolved_bgm_tracks):
                start_sec = max(0.0, float(track.start_sec or 0.0))
                if start_sec >= total_dur - 0.05:
                    continue
                max_avail = total_dur - start_sec
                src_offset = max(0.0, float(track.source_offset_sec or 0.0))

                if track.duration_sec is not None and float(track.duration_sec) > 0.05:
                    play_len = min(float(track.duration_sec), max_avail)
                elif track.loop:
                    play_len = max_avail
                else:
                    try:
                        src_dur = max(0.1, float(probe_media(track.bgm_path).get("duration") or 0.0) - src_offset)
                    except Exception:
                        src_dur = max_avail
                    play_len = min(src_dur, max_avail)

                if play_len < 0.05:
                    continue

                in_idx = 1 + len(bgm_pads)
                if track.loop:
                    bgm_input_args += ["-stream_loop", "-1"]
                if src_offset > 0.05:
                    bgm_input_args += ["-ss", f"{src_offset:.3f}"]
                bgm_input_args += ["-i", str(track.bgm_path)]

                fade_in = max(0.0, min(float(track.fade_in_sec or 0.0), play_len / 2.5))
                fade_out = max(0.0, min(float(track.fade_out_sec or 0.0), play_len / 2.5))
                fade_out_start = max(0.0, play_len - fade_out)
                delay_ms = int(round(start_sec * 1000))

                chain = [
                    "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo",
                    f"atrim=0:{play_len:.3f}",
                    "asetpts=PTS-STARTPTS",
                    f"volume={max(0.0, float(track.volume)):.3f}",
                ]
                if fade_in > 0.05:
                    chain.append(f"afade=t=in:st=0:d={fade_in:.2f}")
                if fade_out > 0.05:
                    chain.append(f"afade=t=out:st={fade_out_start:.3f}:d={fade_out:.2f}")
                if delay_ms > 0:
                    chain.append(f"adelay={delay_ms}|{delay_ms}")
                chain.append(f"apad=whole_dur={total_dur:.3f}")
                chain.append(f"atrim=0:{total_dur:.3f}")

                pad_name = f"[bgm_{t_idx}]"
                filter_parts.append(f"[{in_idx}:a]{','.join(chain)}{pad_name}")
                bgm_pads.append(pad_name)

            if not bgm_pads:
                # All tracks placed beyond video duration -> silent BGM bed
                filter_parts.append(f"anullsrc=channel_layout=stereo:sample_rate=48000,atrim=0:{total_dur:.3f}[bgm_mix]")
            elif len(bgm_pads) == 1:
                filter_parts.append(f"{bgm_pads[0]}anull[bgm_mix]")
            else:
                filter_parts.append(
                    f"{''.join(bgm_pads)}amix=inputs={len(bgm_pads)}:duration=longest:dropout_transition=0:normalize=0,atrim=0:{total_dur:.3f}[bgm_mix]"
                )

            if req.audio_mode == "bgm_only":
                filter_parts.append("[bgm_mix]anull[aout]")
            else:
                orig_chain = (
                    f"aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
                    f"volume={max(0.0, req.orig_volume):.3f}"
                )
                filter_parts.append(f"[0:a]{orig_chain}[orig]")
                filter_parts.append(
                    "[orig][bgm_mix]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]"
                )

            filter_complex = ";".join(filter_parts)

            cmd_final = (
                ["ffmpeg", "-y", "-i", str(merged_path)]
                + bgm_input_args
                + [
                    "-filter_complex",
                    filter_complex,
                    "-map",
                    "0:v:0",
                    "-map",
                    "[aout]",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "256k",
                    "-movflags",
                    "+faststart",
                    "-shortest",
                    str(req.output_path),
                ]
            )
            _run_cmd(cmd_final, "BGM合成・最終書き出し")

        report(100, "書き出しが完了しました！")
        out_meta = probe_media(req.output_path)
        return {
            "output_path": str(req.output_path),
            "duration": out_meta["duration"],
            "size_bytes": out_meta["size_bytes"],
            "copied_clips": copied_count,
            "normalized_clips": normalized_count,
            "mode": "smart_lossless",
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
