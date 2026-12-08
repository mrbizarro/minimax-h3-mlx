"""CPU parity and wiring checks for the optional step-0 text-to-image pass."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest import mock

import mlx.core as mx
import numpy as np
from PIL import Image

mx.set_default_device(mx.cpu)
if mx.default_device() != mx.cpu:
    raise RuntimeError(f"Expected MLX CPU device before tensor work, got {mx.default_device()}")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

from minimax_h3_mlx import h3_image as H  # noqa: E402
from minimax_h3_mlx.adaln import ModulationCache  # noqa: E402
from minimax_h3_mlx.config import TAG_TEXT, TAG_VIDEO  # noqa: E402
from minimax_h3_mlx.dit import MiniMaxH3DiT  # noqa: E402
from test_dit_smoke import tiny_config  # noqa: E402

BASE_REV = "26010372"

_PARITY_SUBPROCESS = """
import hashlib, io, json, sys
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
import mlx.core as mx
mx.set_default_device(mx.cpu)
dev = mx.default_device()
assert dev == mx.cpu, f"expected cpu device, got {dev}"
import numpy as np

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "tests"))

from minimax_h3_mlx import h3_image as H
from minimax_h3_mlx.adaln import ModulationCache
from minimax_h3_mlx.config import TAG_TEXT
from minimax_h3_mlx.dit import MiniMaxH3DiT
from minimax_h3_mlx.h3_image_vae import H3ImageVAE, h3_image_vae_config, decode_to_uint8
from test_dit_smoke import tiny_config

cfg = replace(tiny_config(), latents_dim=24, rope_inv_freq_len=2, audio_enabled=False)
mx.random.seed(42)
dit = MiniMaxH3DiT(cfg)
mx.eval(dit.parameters())
ts = mx.array(H.reference_timesteps(), dtype=mx.float32)
cache = ModulationCache.build(dit, ts, dtype=mx.bfloat16)
heads = (mx.random.normal((6, 96, cfg.hidden_size)) * 0.02, mx.zeros((6, 96)))
cond = mx.random.normal((1, 5, cfg.text_dim))
tags = np.full(5, TAG_TEXT, dtype=np.int64)
buf = io.StringIO()
with redirect_stdout(buf):
    lat = H.denoise_h3_image(dit, cond, tags, 64, 64, cache, heads, seed=7301, verbose=True)
mx.eval(lat)
lat_sha = hashlib.sha256(np.asarray(lat).tobytes()).hexdigest()

vae_cfg = h3_image_vae_config({
    "latent_channels": 24,
    "latents_mean": [0.1 * i for i in range(24)],
    "latents_std": [1.0 + 0.1 * i for i in range(24)],
    "vit_decoder_kwargs": {"dim_head": 64, "heads": 2, "num_layers": 2, "rope_dim_ratio": 0.5,
                           "rope_theta": 100.0, "num_register_tokens": 4},
})
mx.random.seed(43)
vae = H3ImageVAE(vae_cfg)
img = decode_to_uint8(vae, lat)
img_sha = hashlib.sha256(img.tobytes()).hexdigest()
first_log = buf.getvalue().splitlines()[0] if buf.getvalue().splitlines() else ""
print(json.dumps({"device": str(dev), "lat_sha": lat_sha, "img_sha": img_sha, "first_log": first_log}))
"""


def _assert_cpu_device() -> str:
    mx.set_default_device(mx.cpu)
    dev = mx.default_device()
    if dev != mx.cpu:
        raise AssertionError(f"Expected MLX CPU device, got {dev}")
    return str(dev)


def _tiny(seed: int = 0):
    _assert_cpu_device()
    cfg = replace(tiny_config(), latents_dim=24, rope_inv_freq_len=2, audio_enabled=False)
    mx.random.seed(seed)
    dit = MiniMaxH3DiT(cfg)
    mx.eval(dit.parameters())
    ts = mx.array(H.reference_timesteps(), dtype=mx.float32)
    cache = ModulationCache.build(dit, ts, dtype=mx.bfloat16)
    heads = (mx.random.normal((6, 96, cfg.hidden_size)) * 0.02, mx.zeros((6, 96)))
    return cfg, dit, cache, heads


class TestInitPassDenoise(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dev = _assert_cpu_device()
        print(f"test_h3_image_init_pass device: {dev}", flush=True)

    def test_init_image_is_64x64_black_rgb(self):
        im = H.init_conditioning_image()
        self.assertEqual(im.mode, "RGB")
        self.assertEqual(im.size, (64, 64))
        arr = np.asarray(im)
        self.assertEqual(arr.shape, (64, 64, 3))
        self.assertEqual(int(arr.max()), 0)

    def test_default_off_is_bit_identical_to_base_26010372_on_cpu(self):
        dev = _assert_cpu_device()
        chk = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--verify", f"{BASE_REV}^{{commit}}"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        if chk.returncode != 0:
            self.fail(f"base commit {BASE_REV} not reachable from {ROOT}: {chk.stderr.strip()}")
        with tempfile.TemporaryDirectory(prefix="h3-init-base-") as td:
            base_wt = Path(td) / f"base-{BASE_REV}"
            base_wt.mkdir()
            p_arch = subprocess.Popen(["git", "-C", str(ROOT), "archive", BASE_REV], stdout=subprocess.PIPE)
            try:
                subprocess.run(["tar", "-x", "-C", str(base_wt)], stdin=p_arch.stdout, check=True)
            finally:
                if p_arch.stdout is not None:
                    p_arch.stdout.close()
                if p_arch.wait() != 0:
                    self.fail(f"git archive {BASE_REV} failed")
            out_base = json.loads(subprocess.check_output([sys.executable, "-B", "-c", _PARITY_SUBPROCESS, str(base_wt)], text=True))
            out_cand = json.loads(subprocess.check_output([sys.executable, "-B", "-c", _PARITY_SUBPROCESS, str(ROOT)], text=True))
        self.assertEqual(out_base["device"], str(mx.Device(mx.cpu)))
        self.assertEqual(out_cand["device"], str(mx.Device(mx.cpu)))
        self.assertEqual(out_base["device"], dev)
        self.assertEqual(out_base["lat_sha"], out_cand["lat_sha"])
        self.assertEqual(out_base["img_sha"], out_cand["img_sha"])
        self.assertEqual(out_base["first_log"], out_cand["first_log"])
        print(f"real-base parity ({BASE_REV} vs HEAD) device={out_cand['device']} lat={out_cand['lat_sha'][:16]} img={out_cand['img_sha'][:16]}", flush=True)

    def test_default_off_is_bit_identical_and_logs_unchanged(self):
        _assert_cpu_device()
        cfg, dit, cache, heads = _tiny(seed=11)
        mx.random.seed(12)
        cond = mx.random.normal((1, 5, cfg.text_dim))
        tags = np.full(5, TAG_TEXT, dtype=np.int64)

        buf_a, buf_b = io.StringIO(), io.StringIO()
        with redirect_stdout(buf_a):
            a = H.denoise_h3_image(dit, cond, tags, 64, 64, cache, heads, seed=7, verbose=True)
        with redirect_stdout(buf_b):
            b = H.denoise_h3_image(dit, cond, tags, 64, 64, cache, heads, seed=7, verbose=True,
                                   init_cond=None, init_text_tags=None)
        self.assertEqual(np.asarray(a).tobytes(), np.asarray(b).tobytes())
        # Same first log line (no extra marker when off)
        self.assertEqual(buf_a.getvalue().splitlines()[0], buf_b.getvalue().splitlines()[0])

    def test_step_zero_only_uses_init_conditioning(self):
        cfg, dit, cache, heads = _tiny(seed=19)
        mx.random.seed(20)
        cond = mx.random.normal((1, 5, cfg.text_dim))
        tags = np.full(5, TAG_TEXT, dtype=np.int64)
        init_cond = mx.random.normal((1, 9, cfg.text_dim))
        init_tags = np.array([TAG_TEXT, TAG_VIDEO, TAG_VIDEO, TAG_VIDEO,
                              TAG_TEXT, TAG_TEXT, TAG_TEXT, TAG_TEXT, TAG_TEXT], dtype=np.int64)

        baseline = H.denoise_h3_image(dit, cond, tags, 64, 64, cache, heads, seed=7, verbose=False)

        seen_text_lens = []
        seen_seq_lens = []
        orig = dit.__class__.__call__

        def spy(self, video, audio, text, *a, **k):
            seen_text_lens.append(int(text.shape[1]))
            # token_tags is a[2]
            seen_seq_lens.append(int(a[2].shape[0]))
            return orig(self, video, audio, text, *a, **k)

        dit.__class__.__call__ = spy
        try:
            out_a = H.denoise_h3_image(dit, cond, tags, 64, 64, cache, heads, seed=7, verbose=False,
                                       init_cond=init_cond, init_text_tags=init_tags)
            out_b = H.denoise_h3_image(dit, cond, tags, 64, 64, cache, heads, seed=7, verbose=False,
                                       init_cond=init_cond, init_text_tags=init_tags)
        finally:
            dit.__class__.__call__ = orig

        self.assertEqual(seen_text_lens[:6], [9, 5, 5, 5, 5, 5])
        self.assertEqual(seen_seq_lens[:6], [9 + 4, 5 + 4, 5 + 4, 5 + 4, 5 + 4, 5 + 4])
        self.assertEqual(np.asarray(out_a).tobytes(), np.asarray(out_b).tobytes())
        self.assertTrue(bool(mx.all(mx.isfinite(out_a)).item()))
        self.assertNotEqual(
            hashlib.sha256(np.asarray(baseline).tobytes()).hexdigest(),
            hashlib.sha256(np.asarray(out_a).tobytes()).hexdigest(),
        )

    def test_validation_refuses_partial_or_edit_init_cond(self):
        cfg, dit, cache, heads = _tiny(seed=23)
        cond = mx.random.normal((1, 5, cfg.text_dim))
        tags = np.full(5, TAG_TEXT, dtype=np.int64)
        init_cond = mx.random.normal((1, 7, cfg.text_dim))
        init_tags = np.full(7, TAG_TEXT, dtype=np.int64)

        with self.assertRaises(ValueError):
            H.denoise_h3_image(dit, cond, tags, 64, 64, cache, heads, verbose=False, init_cond=init_cond)
        with self.assertRaises(ValueError):
            H.denoise_h3_image(dit, cond, tags, 64, 64, cache, heads, verbose=False, init_text_tags=init_tags)
        ref_rows = mx.zeros((4, 96), dtype=mx.float32)
        with self.assertRaises(ValueError):
            H.denoise_h3_image(dit, cond, tags, 64, 64, cache, heads, verbose=False,
                               reference_rows=ref_rows, reference_grids=((4, 4),),
                               init_cond=init_cond, init_text_tags=init_tags)


class TestInitPassRunner(unittest.TestCase):
    def _run_stubbed(self, *, memory, references=None, init_pass=False, uses_gemma=False):
        calls = {"te_init": [], "te_encode": [], "denoise": []}

        class FakeTextEncoder:
            def __init__(self, model_dir, load_vision=False, verbose=False, config_path=None, stream=False):
                calls["te_init"].append({"load_vision": load_vision, "stream": stream})

            def encode(self, prompt, images=None, label_format="<Picture {n}>: "):
                calls["te_encode"].append({
                    "prompt": prompt,
                    "images": [(im.mode, im.size, int(np.asarray(im).max())) for im in (images or [])],
                    "label_format": label_format,
                })
                n = 9 if images else 5
                return mx.zeros((1, n, 8), dtype=mx.float32), np.full(n, TAG_TEXT, dtype=np.int64)

        if uses_gemma:
            FakeTextEncoder.uses_gemma = True

        def fake_denoise(dit, cond, tags, ch, cw, cache, heads, **kw):
            calls["denoise"].append({
                "cond_len": int(cond.shape[1]),
                "init_cond_len": None if kw.get("init_cond") is None else int(kw["init_cond"].shape[1]),
                "has_refs": kw.get("reference_rows") is not None,
            })
            fake_denoise.last_step_seconds = [0.1] * 6
            return mx.zeros((1, 24, 1, ch // 16, cw // 16), dtype=mx.float32)

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "dit").mkdir()
            (root / "vae").mkdir()
            (root / "vae" / "config.json").write_text(json.dumps({"latent_channels": 24}))

            fake_dit = mock.MagicMock()
            fake_dit.streamer = None
            fake_vae = mock.MagicMock()

            with (
                mock.patch("minimax_h3_mlx.text_encoder.MiniMaxH3TextEncoder", FakeTextEncoder),
                mock.patch("minimax_h3_mlx.load.load_dit", return_value=fake_dit),
                mock.patch.object(H, "load_modulation_cache", return_value=mock.MagicMock()),
                mock.patch.object(H, "load_pdd_heads", return_value=mock.MagicMock()),
                mock.patch.object(H, "denoise_h3_image", side_effect=fake_denoise),
                mock.patch("minimax_h3_mlx.h3_image_vae.load_h3_image_vae", return_value=fake_vae),
                mock.patch("minimax_h3_mlx.h3_image_vae.load_h3_image_vae_encoder", return_value=mock.MagicMock()),
                mock.patch("minimax_h3_mlx.h3_image_vae.decode_to_uint8",
                           side_effect=lambda vae, lat: np.zeros((64, 64, 3), dtype=np.uint8)),
                mock.patch.object(H, "encode_reference_rows", return_value=mx.zeros((4, 96), dtype=mx.float32)),
                mock.patch.object(H, "vae_reference", side_effect=lambda img, short_edge=None: (img, (4, 4))),
            ):
                runner = H.H3ImageRunner(root, root, memory=memory)
                runner.generate("hello", 64, 64, seed=5, verbose=False,
                                min_generation_area=None, references=references, init_pass=init_pass)
                return calls, runner.metrics

    def test_off_vs_on_across_resident_and_lowmem_and_edits(self):
        # Off on resident: no vision tower, single encode, no init_cond
        c_off, m_off = self._run_stubbed(memory=H.RESIDENT, init_pass=False)
        self.assertEqual(c_off["te_init"], [{"load_vision": False, "stream": False}])
        self.assertEqual(len(c_off["te_encode"]), 1)
        self.assertIsNone(c_off["denoise"][0]["init_cond_len"])
        self.assertNotIn("init_pass", m_off)

        # On on resident: vision tower loaded, black 64x64 encoded first, then plain prompt
        c_res, _ = self._run_stubbed(memory=H.RESIDENT, init_pass=True)
        self.assertEqual(c_res["te_init"], [{"load_vision": True, "stream": False}])
        self.assertEqual(len(c_res["te_encode"]), 2)
        self.assertEqual(c_res["te_encode"][0]["images"], [("RGB", (64, 64), 0)])
        self.assertEqual(c_res["te_encode"][0]["label_format"], H.EDIT_LABEL)
        self.assertEqual(c_res["te_encode"][1]["images"], [])
        self.assertEqual(c_res["denoise"][0]["init_cond_len"], 9)

        # On on lowmem (streamed text + streamed DiT): streams text encoder with vision
        c_low, _ = self._run_stubbed(memory=H.LOWMEM, init_pass=True)
        self.assertEqual(c_low["te_init"], [{"load_vision": True, "stream": True}])
        self.assertEqual(len(c_low["te_encode"]), 2)
        self.assertEqual(c_low["denoise"][0]["init_cond_len"], 9)

        # Edit (references present): ignores init_pass, keeps edit path untouched
        ref = Image.new("RGB", (64, 64), (120, 80, 40))
        c_edit, _ = self._run_stubbed(memory=H.RESIDENT, references=[ref], init_pass=True)
        self.assertEqual(len(c_edit["te_encode"]), 1)
        self.assertIsNone(c_edit["denoise"][0]["init_cond_len"])
        self.assertTrue(c_edit["denoise"][0]["has_refs"])

        # Small-pack Gemma encoder: skips vision init pass cleanly
        c_gemma, _ = self._run_stubbed(memory=H.RESIDENT, init_pass=True, uses_gemma=True)
        self.assertEqual(c_gemma["te_init"], [{"load_vision": False, "stream": False}])
        self.assertEqual(len(c_gemma["te_encode"]), 1)
        self.assertIsNone(c_gemma["denoise"][0]["init_cond_len"])


if __name__ == "__main__":
    unittest.main()
