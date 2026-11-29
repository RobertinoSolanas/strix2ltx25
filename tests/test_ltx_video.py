#!/usr/bin/env python3
"""Self-contained tests for ltx_video.py (no server, no pytest needed).

    python tests/test_ltx_video.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ltx_video as L  # noqa: E402


class Args:
    """Stand-in for argparse.Namespace covering everything build_graph reads."""

    def __init__(self, **kw):
        d = dict(upscale=True, audio=True, enhance=False, decode="tiled", tile_size=768,
                 strength=0.7, refine_strength=1.0, steps=8, refine_steps=3,
                 sampler="euler_ancestral",
                 cfg=1.0, audio_cfg=1.0, seed=42, img_compression=18,
                 always_encode_negative=False,
                 audio_volume_db=0,
                 filename_prefix="video/test", unet="u.safetensors", clip="c.safetensors",
                 enhance_clip="e.safetensors", video_vae="v.safetensors",
                 audio_vae="a.safetensors", upscaler="x.safetensors")
        d.update(kw)
        self.__dict__.update(d)


def test_frame_count_is_8n_plus_1():
    for n, want in ((5.0, 121), (1.0, 25), (2.0, 49), (0.2, 9)):
        got = L.frame_count(n, 24)
        assert got == want, f"{n}s -> {got}, want {want}"
        assert (got - 1) % 8 == 0, f"{got} is not on the 8k+1 grid"
    assert (L.frame_count(3.33, 30) - 1) % 8 == 0


def test_snap():
    assert L.snap(1216.4, 64) == 1216
    assert L.snap(1200, 64) == 1216
    assert L.snap(10, 32) == 32          # never below the multiple
    assert L.snap(47, 32) == 32          # nearest, not ceil
    assert L.snap(56, 32) == 64


def test_fit_dims_keeps_aspect_and_multiple():
    for (w, h) in ((1280, 557), (832, 1216), (1920, 1080), (1000, 1000)):
        W, H = L.fit_dims(w, h, 0.65, 64)
        assert W % 64 == 0 and H % 64 == 0, (W, H)
        assert abs((W / H) / (w / h) - 1) < 0.03, f"aspect drifted: {w}x{h} -> {W}x{H}"
        assert abs(W * H / 1e6 - 0.65) < 0.12, f"MP drifted: {W}x{H}"
    # 16:9 has an exact multiple-of-64 fit, so it must come out clean
    assert L.fit_dims(1920, 1080, 0.65, 64) == (1024, 576)


def test_validate_graph_catches_bare_node_ids():
    good = {"1": {"class_type": "A", "inputs": {}},
            "2": {"class_type": "B", "inputs": {"src": ["1", 0]}}}
    L.validate_graph(good)                      # must not raise
    bad = {"1": {"class_type": "A", "inputs": {}},
           "2": {"class_type": "B", "inputs": {"src": "1"}}}   # the bug we actually hit
    try:
        L.validate_graph(bad)
    except SystemExit as e:
        assert "did you mean" in str(e)
    else:
        raise AssertionError("validate_graph let a mis-wired link through")


def _classes(graph):
    return [v["class_type"] for v in graph.values()]


def _check_links(graph):
    for nid, v in graph.items():
        for k, val in v["inputs"].items():
            if isinstance(val, list):
                assert val[0] in graph, f"{nid}.{k} -> unknown node {val[0]}"
                assert isinstance(val[1], int)


def test_graph_variants():
    for audio in (True, False):
        for upscale in (True, False):
            for enhance in (True, False):
                g = L.build_graph("photo.jpg", "a prompt", "neg", 121, 24, 1216, 512,
                                  Args(audio=audio, upscale=upscale, enhance=enhance))
                c = _classes(g)
                _check_links(g)
                assert c[0] == "LoadImage" and c[-1] == "SaveVideo", c
                assert c.count("SamplerCustomAdvanced") == (2 if upscale else 1)
                assert ("LTXVLatentUpsampler" in c) == upscale
                assert ("LTXVEmptyLatentAudio" in c) == audio
                assert ("LTXVAudioVAEDecode" in c) == audio
                assert ("TextGenerateLTX2Prompt" in c) == enhance
                assert ("VAEDecodeTiled" in c) and ("VAEDecode" not in c)
                guider = "LTXVDualCFGGuider" if audio else "CFGGuider"
                assert guider in c, c

                # regression: the prompt must reach CLIPTextEncode, either as the
                # literal text or as a link into the enhancer - never as a bare id
                texts = [v["inputs"]["text"] for v in g.values()
                         if v["class_type"] == "CLIPTextEncode"]
                prompt_ok = ("a prompt" in texts) or (
                    enhance and any(isinstance(t, list) for t in texts))
                assert prompt_ok, texts
                # at cfg 1.0 the negative is not encoded at all (see
                # test_negative_encode_only_when_it_is_used), so it shows up
                # exactly when there are two encodes
                assert ("neg" in texts) == (len(texts) == 2), texts

                # refine pass must re-anchor on the (upscaled) first frame
                if upscale:
                    assert c.count("LTXVImgToVideoInplace") == 2


def test_audio_gain_node():
    on = L.build_graph("p.jpg", "x", "n", 49, 24, 960, 416,
                       Args(audio=True, upscale=False, audio_volume_db=-6))
    off = L.build_graph("p.jpg", "x", "n", 49, 24, 960, 416,
                        Args(audio=True, upscale=False, audio_volume_db=0))
    assert "AudioAdjustVolume" in _classes(on)
    assert "AudioAdjustVolume" not in _classes(off)
    _check_links(on)


def test_negative_encode_only_when_it_is_used():
    def cond(g):
        c = next(v for v in g.values() if v["class_type"] == "LTXVConditioning")
        return c["inputs"]["positive"], c["inputs"]["negative"]

    # cfg 1.0 on both modalities -> comfy discards the uncond pass, so encode once
    for kw in ({"audio": True}, {"audio": False}):
        g = L.build_graph("p.jpg", "x", "n", 49, 24, 960, 416, Args(upscale=False, **kw))
        assert _classes(g).count("CLIPTextEncode") == 1, kw
        assert cond(g)[0] == cond(g)[1], kw
        _check_links(g)

    # any real guidance -> the negative embed matters again
    for kw in ({"cfg": 1.5}, {"audio_cfg": 2.0}, {"always_encode_negative": True}):
        g = L.build_graph("p.jpg", "x", "n", 49, 24, 960, 416,
                          Args(upscale=False, audio=True, **kw))
        assert _classes(g).count("CLIPTextEncode") == 2, kw
        assert cond(g)[0] != cond(g)[1], kw
        _check_links(g)


def test_plain_decode_variant():
    g = L.build_graph("photo.jpg", "p", "n", 49, 24, 960, 416,
                      Args(audio=False, upscale=False, decode="plain"))
    assert "VAEDecode" in _classes(g) and "VAEDecodeTiled" not in _classes(g)


def test_half_res_when_refining():
    g = L.build_graph("photo.jpg", "p", "n", 121, 24, 1216, 512, Args(upscale=True))
    empty = next(v for v in g.values() if v["class_type"] == "EmptyLTXVLatentVideo")
    assert empty["inputs"]["width"] == 608 and empty["inputs"]["height"] == 256, empty
    assert empty["inputs"]["length"] == 121


def test_combo_options_both_object_info_formats():
    # old comfy-core (< 0.46): [[names], {cfg}]
    assert L.combo_options([["a.safetensors", "b.safetensors"], {"image_upload": True}]) \
        == ["a.safetensors", "b.safetensors"]
    # new comfy-core (>= 0.46): ["COMBO", {"options": [names]}]
    assert L.combo_options(["COMBO", {"multiselect": False,
                                      "options": ["RealESRGAN_x4plus.safetensors"]}]) \
        == ["RealESRGAN_x4plus.safetensors"]
    # bare dict, and shapes that carry no choices at all
    assert L.combo_options({"options": ["x"]}) == ["x"]
    assert L.combo_options(["COMBO", {"multiselect": False}]) == []
    assert L.combo_options("COMBO") == []


def test_refine_sigmas_schedule():
    # default must stay byte-identical to the reference workflow's schedule
    REF = "0.85, 0.7250, 0.4219, 0.0"
    assert L.refine_sigmas(3) == REF, L.refine_sigmas(3)
    assert L.refine_sigmas(2) == "0.85, 0.7250, 0.0"
    assert L.refine_sigmas(1) == "0.85, 0.0"
    # clamped, never empty, always ends at 0.0, always descending
    for n in (0, 1, 2, 3, 4, 99):
        s = L.refine_sigmas(n)
        vals = [float(v) for v in s.split(",")]
        assert vals[-1] == 0.0 and vals[0] == 0.85, s
        assert vals == sorted(vals, reverse=True), s

    # and the graph actually uses what was asked for
    for n, want in ((3, REF), (2, "0.85, 0.7250, 0.0")):
        g = L.build_graph("p.jpg", "x", "n", 49, 24, 960, 416,
                          Args(upscale=True, refine_steps=n))
        sig = [v["inputs"]["sigmas"] for v in g.values() if v["class_type"] == "ManualSigmas"]
        assert want in sig, (n, sig)
        assert len(sig) == 2, sig          # base pass + refine pass


def test_plain_decode_is_refused():
    """--decode plain wedged this GPU (see README findings) -> main() must stop it
    before a prompt is ever submitted.  Checked here because the exit happens
    before any file or network access."""
    base = ["-i", "photo.jpg", "-p", "hi", "-d", "1"]
    try:
        L.main(base + ["--decode", "plain"])
    except SystemExit as e:
        assert "refused" in str(e), e
    else:
        raise AssertionError("--decode plain went through without the override")
    # the graph builder itself still supports it (--dry-run never touches the GPU)
    g = L.build_graph("photo.jpg", "p", "n", 49, 24, 960, 416, Args(decode="plain"))
    assert "VAEDecode" in _classes(g) and "VAEDecodeTiled" not in _classes(g)


def main():
    tests = [(k, v) for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as e:                       # noqa: BLE001
            failed += 1
            print(f"  FAIL  {name}: {e.__class__.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
