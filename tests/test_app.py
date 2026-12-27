import os
import subprocess
import tempfile
import time
from pathlib import Path

from fastapi.testclient import TestClient


def make_clip(path: Path, dur: float, size: str, fps: int, with_audio: bool, freq: int = 440):
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=duration={dur}:size={size}:rate={fps}",
    ]
    if with_audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency={freq}:duration={dur}:sample_rate=48000"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", str(fps)]
    if with_audio:
        cmd += ["-c:a", "aac", "-ar", "48000", "-ac", "2"]
    else:
        cmd += ["-an"]
    cmd.append(str(path))
    subprocess.run(cmd, check=True, capture_output=True)


def make_bgm(path: Path, dur: float = 5.0):
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=261.6:duration={dur}:sample_rate=48000",
        "-ac",
        "2",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "128k",
        str(path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def run_all_tests():
    with tempfile.TemporaryDirectory(prefix="tjs_test_") as tmp:
        tmp_path = Path(tmp)
        videos_dir = tmp_path / "travel_join"
        bgm_dir = tmp_path / "bgm"
        output_dir = tmp_path / "output"
        cache_dir = tmp_path / "cache"
        for d in (videos_dir, bgm_dir, output_dir, cache_dir):
            d.mkdir(parents=True, exist_ok=True)

        # Create realistic seg001..seg005 sequence
        make_clip(videos_dir / "seg001.mp4", 8.0, "1280x720", 30, with_audio=True, freq=440)   # long clip to trim
        make_clip(videos_dir / "seg002.mp4", 3.0, "1280x720", 30, with_audio=False)             # silent Muse 3s photo clip
        make_clip(videos_dir / "seg003.mp4", 4.0, "1280x720", 30, with_audio=True, freq=523)    # will be excluded
        make_clip(videos_dir / "seg004.mp4", 3.0, "720x1280", 24, with_audio=True, freq=659)    # mismatched vertical phone clip
        make_clip(videos_dir / "seg005.mp4", 4.0, "1280x720", 30, with_audio=True, freq=784)    # compatible clip
        proxy_dir = videos_dir / "Proxy"
        proxy_dir.mkdir(parents=True, exist_ok=True)
        make_clip(proxy_dir / "seg001.mp4", 8.0, "640x360", 30, with_audio=True, freq=440)      # lightweight proxy
        make_bgm(bgm_dir / "vlog_theme.mp3", 5.0)
        sub_bgm_dir = bgm_dir / "travel"
        sub_bgm_dir.mkdir(parents=True, exist_ok=True)
        make_bgm(sub_bgm_dir / "vlog_theme2.mp3", 5.0)

        os.environ["MEDIA_ROOT"] = str(videos_dir)
        os.environ["BGM_ROOT"] = str(bgm_dir)
        os.environ["OUTPUT_ROOT"] = str(output_dir)
        os.environ["CACHE_ROOT"] = str(cache_dir)

        from app.main import app
        from app.ffmpeg_engine import probe_media

        client = TestClient(app)

        # 1. Index HTML & folders
        r = client.get("/")
        assert r.status_code == 200 and "Travel Join Studio" in r.text

        r = client.get("/api/folders")
        assert r.status_code == 200
        folders = r.json()["folders"]
        assert folders[0]["path"] == "." and folders[0]["video_count"] == 5

        # 2. Sequential clips load & compatibility check
        r = client.get("/api/folders/clips?folder=.")
        assert r.status_code == 200
        data = r.json()
        names = [s["filename"] for s in data["segments"]]
        assert names == ["seg001.mp4", "seg002.mp4", "seg003.mp4", "seg004.mp4", "seg005.mp4"], names
        files_map = {f["name"]: f for f in data["files"]}
        assert files_map["seg001.mp4"]["compatible"] is True
        assert files_map["seg002.mp4"]["compatible"] is True
        assert files_map["seg002.mp4"]["has_audio"] is False
        assert files_map["seg004.mp4"]["compatible"] is False

        # 3. Thumbnail & Range stream (with Proxy auto-priority)
        assert data["proxy_count"] == 1
        assert files_map["seg001.mp4"]["has_proxy"] is True
        assert files_map["seg002.mp4"]["has_proxy"] is False

        r = client.get("/api/media/thumb?folder=.&name=seg001.mp4")
        assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg" and len(r.content) > 500

        r = client.get("/api/media/stream?folder=.&name=seg001.mp4", headers={"Range": "bytes=0-1023"})
        assert r.status_code == 206 and len(r.content) == 1024 and r.headers.get("x-media-quality") == "proxy"

        r_orig = client.get("/api/media/stream?folder=.&name=seg001.mp4&quality=original", headers={"Range": "bytes=0-1023"})
        assert r_orig.status_code == 206 and r_orig.headers.get("x-media-quality") == "original"

        # 4. BGM list (including recursive subfolder) & stream
        r = client.get("/api/bgm?folder=.")
        assert r.status_code == 200
        bgm_list = r.json()["bgm_files"]
        assert {b["id"] for b in bgm_list} == {"vlog_theme.mp3", "travel/vlog_theme2.mp3"}, bgm_list
        sub_entry = next(b for b in bgm_list if b["id"] == "travel/vlog_theme2.mp3")
        assert sub_entry["folder"] == "travel" and sub_entry["name"] == "vlog_theme2.mp3"
        r_bs = client.get("/api/bgm/stream?id=travel/vlog_theme2.mp3&folder=.")
        assert r_bs.status_code == 200 and len(r_bs.content) > 1000

        # 5. Project save & restore
        edited_segments = data["segments"]
        edited_segments[0]["in_sec"] = 2.0
        edited_segments[0]["out_sec"] = 6.0  # trim 8s -> 4s
        edited_segments[2]["excluded"] = True  # exclude seg003
        r = client.post(
            "/api/project/save",
            json={
                "folder": ".",
                "segments": edited_segments,
                "audio_mode": "mix",
                "bgm_name": "vlog_theme.mp3",
                "orig_volume": 1.0,
                "bgm_volume": 0.3,
                "bgm_loop": True,
                "fade_in_sec": 0.5,
                "fade_out_sec": 2.0,
                "vertical_fill": "blur",
                "output_filename": "mixed_vlog.mp4",
            },
        )
        assert r.status_code == 200

        r2 = client.get("/api/folders/clips?folder=.")
        assert r2.json()["has_saved_project"] is True
        assert r2.json()["segments"][2]["excluded"] is True
        assert r2.json()["segments"][0]["in_sec"] == 2.0

        def wait_job(job_id: str) -> dict:
            for _ in range(120):
                jr = client.get(f"/api/export/{job_id}").json()
                if jr["status"] in ("done", "error"):
                    return jr
                time.sleep(0.25)
            raise TimeoutError("Export job timed out")

        # 6. Export Test A: Pure lossless direct fast-path (seg001 + seg005 untrimmed, orig_only)
        r = client.post(
            "/api/export",
            json={
                "folder": ".",
                "segments": [
                    {"uid": "a1", "filename": "seg001.mp4", "excluded": False, "in_sec": 0.0, "out_sec": 8.0, "trim_mode": "copy"},
                    {"uid": "a2", "filename": "seg005.mp4", "excluded": False, "in_sec": 0.0, "out_sec": 4.0, "trim_mode": "copy"},
                ],
                "audio_mode": "orig_only",
                "output_filename": "pure_lossless.mp4",
            },
        )
        assert r.status_code == 200
        job_a = wait_job(r.json()["job_id"])
        assert job_a["status"] == "done", job_a
        assert job_a["result"]["mode"] == "pure_lossless_direct", job_a["result"]
        meta_a = probe_media(output_dir / "pure_lossless.mp4")
        assert 11.5 <= meta_a["duration"] <= 12.5, meta_a
        print("PASS Test A (pure lossless direct):", job_a["result"])

        # 7. Export Test B: Smart lossless + trim + silent Muse clip + excluded clip + vertical blur + BGM mix
        r = client.post(
            "/api/export",
            json={
                "folder": ".",
                "segments": edited_segments,
                "audio_mode": "mix",
                "bgm_name": "vlog_theme.mp3",
                "orig_volume": 1.0,
                "bgm_volume": 0.3,
                "bgm_loop": True,
                "fade_in_sec": 0.5,
                "fade_out_sec": 2.0,
                "vertical_fill": "blur",
                "output_filename": "smart_mix.mp4",
            },
        )
        assert r.status_code == 200
        job_b = wait_job(r.json()["job_id"])
        assert job_b["status"] == "done", job_b
        assert job_b["result"]["copied_clips"] == 3, job_b["result"]      # seg001, seg002(silent), seg005
        assert job_b["result"]["normalized_clips"] == 1, job_b["result"]  # seg004(vertical 24fps)
        meta_b = probe_media(output_dir / "smart_mix.mp4")
        assert meta_b["has_video"] and meta_b["has_audio"], meta_b
        assert meta_b["width"] == 1280 and meta_b["height"] == 720, meta_b
        assert 13.0 <= meta_b["duration"] <= 15.5, meta_b
        print("PASS Test B (smart lossless + trim + silent Muse + vertical blur + BGM mix):", job_b["result"])

        # 8. Export Test C: BGM-only + exact frame-accurate trim
        r = client.post(
            "/api/export",
            json={
                "folder": ".",
                "segments": [
                    {"uid": "c1", "filename": "seg001.mp4", "excluded": False, "in_sec": 1.5, "out_sec": 4.5, "trim_mode": "exact"},
                    {"uid": "c2", "filename": "seg002.mp4", "excluded": False, "in_sec": 0.0, "out_sec": 3.0, "trim_mode": "copy"},
                ],
                "audio_mode": "bgm_only",
                "bgm_name": "vlog_theme.mp3",
                "bgm_volume": 0.6,
                "bgm_loop": True,
                "fade_in_sec": 0.5,
                "fade_out_sec": 1.0,
                "output_filename": "bgm_only_exact.mp4",
            },
        )
        assert r.status_code == 200
        job_c = wait_job(r.json()["job_id"])
        assert job_c["status"] == "done", job_c
        assert job_c["result"]["copied_clips"] == 1 and job_c["result"]["normalized_clips"] == 1, job_c["result"]
        meta_c = probe_media(output_dir / "bgm_only_exact.mp4")
        assert meta_c["has_audio"] and 5.5 <= meta_c["duration"] <= 6.5, meta_c
        print("PASS Test C (BGM-only + exact trim):", job_c["result"])

        # 9. Export Test D: Multi-BGM timeline export (2 tracks overlapping + original resolution preserved despite Proxy)
        r = client.post(
            "/api/export",
            json={
                "folder": ".",
                "segments": [
                    {"uid": "d1", "filename": "seg001.mp4", "excluded": False, "in_sec": 0.0, "out_sec": 8.0, "trim_mode": "copy"},
                    {"uid": "d2", "filename": "seg005.mp4", "excluded": False, "in_sec": 0.0, "out_sec": 4.0, "trim_mode": "copy"},
                ],
                "audio_mode": "mix",
                "orig_volume": 0.8,
                "bgm_tracks": [
                    {"uid": "t1", "bgm_name": "vlog_theme.mp3", "start_sec": 0.0, "duration_sec": 5.0, "volume": 0.3, "fade_in_sec": 0.5, "fade_out_sec": 1.5, "loop": False},
                    {"uid": "t2", "bgm_name": "travel/vlog_theme2.mp3", "start_sec": 3.5, "duration_sec": 8.5, "volume": 0.35, "fade_in_sec": 1.5, "fade_out_sec": 2.0, "loop": True},
                ],
                "output_filename": "multi_bgm.mp4",
            },
        )
        assert r.status_code == 200
        job_d = wait_job(r.json()["job_id"])
        assert job_d["status"] == "done", job_d
        assert job_d["result"]["copied_clips"] == 2 and job_d["result"]["normalized_clips"] == 0, job_d["result"]
        meta_d = probe_media(output_dir / "multi_bgm.mp4")
        assert meta_d["width"] == 1280 and meta_d["height"] == 720, meta_d  # Original, NOT 640x360 proxy!
        assert meta_d["has_audio"] and 11.5 <= meta_d["duration"] <= 12.5, meta_d
        print("PASS Test D (multi-BGM timeline + original lossless despite proxy):", job_d["result"])

        # 10. Outputs listing & download
        r = client.get("/api/outputs")
        assert r.status_code == 200 and len(r.json()["outputs"]) == 4
        r = client.get("/api/outputs/download/smart_mix.mp4")
        assert r.status_code == 200 and len(r.content) > 10000

        # 11. Auth middleware: constant-time X-API-Key, media token scoping, and brute-force rate limiting
        test_key = "test-secret-access-key-0123456789"
        os.environ["API_KEY"] = test_key
        try:
            r = client.get("/api/auth/status")
            assert r.status_code == 200 and r.json()["auth_required"] is True

            # Missing key -> 401
            r = client.get("/api/folders")
            assert r.status_code == 401

            # Wrong key -> 401
            r = client.get("/api/folders", headers={"X-API-Key": "wrong-key"})
            assert r.status_code == 401

            # Valid key -> 200 + session media token
            r = client.get("/api/folders", headers={"X-API-Key": test_key})
            assert r.status_code == 200

            r_sess = client.post("/api/auth/session", headers={"X-API-Key": test_key})
            assert r_sess.status_code == 200
            mt = r_sess.json()["media_token"]
            assert "." in mt

            # Media token works for stream & download, but NOT for JSON APIs
            r_stream = client.get(f"/api/media/stream?folder=.&name=seg001.mp4&mt={mt}", headers={"Range": "bytes=0-1023"})
            assert r_stream.status_code == 206
            r_dl = client.get(f"/api/outputs/download/smart_mix.mp4?mt={mt}")
            assert r_dl.status_code == 200
            r_blocked = client.get(f"/api/folders?mt={mt}")
            assert r_blocked.status_code == 401

            # Brute-force rate limit triggers 429 from a dedicated IP
            for _ in range(10):
                r_bad = client.get("/api/folders", headers={"X-Real-IP": "203.0.113.55", "X-API-Key": "bad"})
                assert r_bad.status_code == 401
            r_rl = client.get("/api/folders", headers={"X-Real-IP": "203.0.113.55", "X-API-Key": test_key})
            assert r_rl.status_code == 429
            print("PASS Test E (API key auth + signed media token + brute-force rate limit)")
        finally:
            os.environ.pop("API_KEY", None)

        print("ALL E2E TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()
