import ctypes
import math
import os
import random
import struct
import tempfile
import unittest
from pathlib import Path

SPES_ROOT = Path(__file__).resolve().parents[1]
HETERO_DYLIB = SPES_ROOT / "build" / "libspes_hetero_moe.dylib"
CPU_DYLIB = SPES_ROOT / "build" / "libspes_moe.dylib"


def _bind_common(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.spes_moe_load.argtypes = [ctypes.c_char_p]
    lib.spes_moe_load.restype = ctypes.c_int
    lib.spes_moe_save.argtypes = [ctypes.c_char_p]
    lib.spes_moe_save.restype = ctypes.c_int
    lib.spes_moe_infer.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.spes_moe_infer.restype = ctypes.c_int
    lib.spes_moe_infer_v2.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.spes_moe_infer_v2.restype = ctypes.c_int
    lib.spes_moe_in_dim.argtypes = []
    lib.spes_moe_in_dim.restype = ctypes.c_int
    lib.spes_moe_n_classes.argtypes = []
    lib.spes_moe_n_classes.restype = ctypes.c_int
    lib.spes_moe_n_experts.argtypes = []
    lib.spes_moe_n_experts.restype = ctypes.c_int
    lib.spes_moe_n_tags.argtypes = []
    lib.spes_moe_n_tags.restype = ctypes.c_int
    lib.spes_moe_embed_dim.argtypes = []
    lib.spes_moe_embed_dim.restype = ctypes.c_int
    lib.spes_moe_version.argtypes = []
    lib.spes_moe_version.restype = ctypes.c_int
    lib.spes_moe_free.argtypes = []
    lib.spes_moe_free.restype = None
    lib.spes_moe_train_file.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.spes_moe_train_file.restype = ctypes.c_int
    return lib


def _load_hetero() -> ctypes.CDLL:
    lib = _bind_common(ctypes.CDLL(str(HETERO_DYLIB)))
    lib.spes_moe_infer_batch.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.spes_moe_infer_batch.restype = ctypes.c_int
    lib.spes_moe_infer_v2_batch.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.spes_moe_infer_v2_batch.restype = ctypes.c_int
    lib.spes_moe_hetero_gpu_available.argtypes = []
    lib.spes_moe_hetero_gpu_available.restype = ctypes.c_int
    lib.spes_moe_hetero_gpu_pct.argtypes = []
    lib.spes_moe_hetero_gpu_pct.restype = ctypes.c_int
    lib.spes_moe_hetero_set_gpu_pct.argtypes = [ctypes.c_int]
    lib.spes_moe_hetero_set_gpu_pct.restype = None
    lib.spes_moe_hetero_device_name.argtypes = []
    lib.spes_moe_hetero_device_name.restype = ctypes.c_char_p
    return lib


@unittest.skipUnless(HETERO_DYLIB.exists(), "build/libspes_hetero_moe.dylib not built")
class TestHeteroMoeEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.lib = _load_hetero()
        self.cpu_lib = _bind_common(ctypes.CDLL(str(CPU_DYLIB))) if CPU_DYLIB.exists() else None

    def tearDown(self) -> None:
        self.lib.spes_moe_free()
        if self.cpu_lib is not None:
            self.cpu_lib.spes_moe_free()

    def test_hetero_symbols_and_split_control(self) -> None:
        gpu_avail = self.lib.spes_moe_hetero_gpu_available()
        self.assertIn(gpu_avail, (0, 1))
        dev_name = self.lib.spes_moe_hetero_device_name().decode("utf-8")
        self.assertTrue(len(dev_name) > 0)

        self.lib.spes_moe_hetero_set_gpu_pct(65)
        self.assertEqual(self.lib.spes_moe_hetero_gpu_pct(), 65)
        self.lib.spes_moe_hetero_set_gpu_pct(-10)
        self.assertEqual(self.lib.spes_moe_hetero_gpu_pct(), 0)
        self.lib.spes_moe_hetero_set_gpu_pct(250)
        self.assertEqual(self.lib.spes_moe_hetero_gpu_pct(), 100)
        self.lib.spes_moe_hetero_set_gpu_pct(80)

    def test_v1_real_checkpoint_batch_matches_asm_baseline(self) -> None:
        ds_path = SPES_ROOT / "data" / "method_2048.bin"
        spmoe_path = SPES_ROOT / "data" / "method_router.spmoe"
        if not (ds_path.exists() and spmoe_path.exists() and self.cpu_lib is not None):
            self.skipTest("method_2048.bin, method_router.spmoe, or libspes_moe.dylib missing")

        self.assertEqual(self.cpu_lib.spes_moe_load(os.fsencode(spmoe_path)), 0)
        self.assertEqual(self.lib.spes_moe_load(os.fsencode(spmoe_path)), 0)

        in_dim = self.lib.spes_moe_in_dim()
        n_cls = self.lib.spes_moe_n_classes()
        self.assertEqual(in_dim, 2048)
        self.assertEqual(n_cls, 12)

        with open(ds_path, "rb") as f:
            n_train, n_test, _, _ = struct.unpack("<4I", f.read(16))
            n_check = min(n_test, 128)
            f.seek(16 + n_train * in_dim * 4)
            x_raw = f.read(n_check * in_dim * 4)

        x_buf = (ctypes.c_float * (n_check * in_dim)).from_buffer_copy(x_raw)

        # Baseline from pure ARM64 ASM libspes_moe.dylib
        ref_preds, ref_e1, ref_e2, ref_probs = [], [], [], []
        p_tmp = (ctypes.c_float * n_cls)()
        e1_tmp, e2_tmp = ctypes.c_int(), ctypes.c_int()
        for i in range(n_check):
            ptr = ctypes.cast(ctypes.addressof(x_buf) + i * in_dim * 4, ctypes.POINTER(ctypes.c_float))
            pred = self.cpu_lib.spes_moe_infer(ptr, p_tmp, ctypes.byref(e1_tmp), ctypes.byref(e2_tmp))
            ref_preds.append(pred)
            ref_e1.append(e1_tmp.value)
            ref_e2.append(e2_tmp.value)
            ref_probs.extend(list(p_tmp))

        for pct in (0, 50, 100):
            self.lib.spes_moe_hetero_set_gpu_pct(pct)
            out_probs = (ctypes.c_float * (n_check * n_cls))()
            out_preds = (ctypes.c_int * n_check)()
            out_e1 = (ctypes.c_int * n_check)()
            out_e2 = (ctypes.c_int * n_check)()
            rc = self.lib.spes_moe_infer_batch(x_buf, n_check, out_probs, out_preds, out_e1, out_e2)
            self.assertEqual(rc, 0)
            self.assertEqual(list(out_preds), ref_preds, f"pred mismatch at gpu_pct={pct}")
            self.assertEqual(list(out_e1), ref_e1, f"e1 mismatch at gpu_pct={pct}")
            self.assertEqual(list(out_e2), ref_e2, f"e2 mismatch at gpu_pct={pct}")
            max_diff = max(abs(a - b) for a, b in zip(ref_probs, out_probs))
            self.assertLess(max_diff, 1e-4, f"max_diff={max_diff} at gpu_pct={pct}")

    def test_v2_real_checkpoint_batch_matches_asm_baseline(self) -> None:
        ds_path = SPES_ROOT / "data" / "track_a_router_2048.bin"
        spmoe_path = SPES_ROOT / "data" / "track_a_router.spmoe"
        if not (ds_path.exists() and spmoe_path.exists() and self.cpu_lib is not None):
            self.skipTest("track_a_router_2048.bin, track_a_router.spmoe, or libspes_moe.dylib missing")

        self.assertEqual(self.cpu_lib.spes_moe_load(os.fsencode(spmoe_path)), 0)
        self.assertEqual(self.lib.spes_moe_load(os.fsencode(spmoe_path)), 0)

        in_dim = self.lib.spes_moe_in_dim()
        n_risk = self.lib.spes_moe_n_classes()
        n_tag = self.lib.spes_moe_n_tags()
        emb_dim = self.lib.spes_moe_embed_dim()
        self.assertEqual((in_dim, n_risk, n_tag, emb_dim), (2048, 8, 12, 128))

        with open(ds_path, "rb") as f:
            magic, ver, nt, nte, dim, nr, ntg, edim = struct.unpack("<8I", f.read(32))
            self.assertEqual(magic, 0x32425053)
            n_check = min(nte, 128)
            f.seek(32 + nt * dim * 4)
            x_raw = f.read(n_check * dim * 4)

        x_buf = (ctypes.c_float * (n_check * dim)).from_buffer_copy(x_raw)

        ref_r, ref_t, ref_rp, ref_tp, ref_emb = [], [], [], [], []
        rp_tmp = (ctypes.c_float * n_risk)()
        tp_tmp = (ctypes.c_float * n_tag)()
        eb_tmp = (ctypes.c_float * emb_dim)()
        rc_tmp, tc_tmp = ctypes.c_int(), ctypes.c_int()
        for i in range(n_check):
            ptr = ctypes.cast(ctypes.addressof(x_buf) + i * dim * 4, ctypes.POINTER(ctypes.c_float))
            self.assertEqual(
                self.cpu_lib.spes_moe_infer_v2(
                    ptr, rp_tmp, tp_tmp, eb_tmp, ctypes.byref(rc_tmp), ctypes.byref(tc_tmp), None, None
                ),
                0,
            )
            ref_r.append(rc_tmp.value)
            ref_t.append(tc_tmp.value)
            ref_rp.extend(list(rp_tmp))
            ref_tp.extend(list(tp_tmp))
            ref_emb.extend(list(eb_tmp))

        for pct in (0, 50, 100):
            self.lib.spes_moe_hetero_set_gpu_pct(pct)
            out_rp = (ctypes.c_float * (n_check * n_risk))()
            out_tp = (ctypes.c_float * (n_check * n_tag))()
            out_emb = (ctypes.c_float * (n_check * emb_dim))()
            out_r = (ctypes.c_int * n_check)()
            out_t = (ctypes.c_int * n_check)()
            rc = self.lib.spes_moe_infer_v2_batch(
                x_buf, n_check, out_rp, out_tp, out_emb, out_r, out_t, None, None
            )
            self.assertEqual(rc, 0)
            self.assertEqual(list(out_r), ref_r, f"risk mismatch at gpu_pct={pct}")
            self.assertEqual(list(out_t), ref_t, f"tag mismatch at gpu_pct={pct}")
            self.assertLess(max(abs(a - b) for a, b in zip(ref_rp, out_rp)), 1e-4)
            self.assertLess(max(abs(a - b) for a, b in zip(ref_tp, out_tp)), 1e-4)
            self.assertLess(max(abs(a - b) for a, b in zip(ref_emb, out_emb)), 1e-4)

    def test_hetero_train_v2_synthetic_and_reload(self) -> None:
        in_dim = 128
        n_risk = 3
        n_tag = 4
        emb_dim = 16
        n_train = 160
        n_test = 32
        rng = random.Random(2026)

        protos = []
        for g in range(n_tag):
            p = [1.0 if k % n_tag == g else 0.0 for k in range(emb_dim)]
            nrm = math.sqrt(sum(v * v for v in p))
            protos.append([v / nrm for v in p])

        samples = []
        for idx in range(n_train + n_test):
            r = idx % n_risk
            t = (idx * 3) % n_tag
            vec = [rng.gauss(0.0, 0.08) for _ in range(in_dim)]
            for k in range(8):
                vec[r * 16 + k] += 1.0
                vec[64 + t * 12 + k] += 1.0
            nrm = math.sqrt(sum(v * v for v in vec))
            vec = [v / nrm for v in vec]
            samples.append((vec, r, t, protos[t]))

        with tempfile.TemporaryDirectory() as tmp:
            ds_path = Path(tmp) / "v2_128.spbin2"
            spmoe_path = Path(tmp) / "v2_128.spmoe"
            with open(ds_path, "wb") as f:
                f.write(struct.pack("<8I", 0x32425053, 2, n_train, n_test, in_dim, n_risk, n_tag, emb_dim))
                for vec, _, _, _ in samples:
                    f.write(struct.pack(f"<{in_dim}f", *vec))
                for _, r, _, _ in samples:
                    f.write(struct.pack("<I", r))
                for _, _, t, _ in samples:
                    f.write(struct.pack("<I", t))
                for _, _, _, pv in samples:
                    f.write(struct.pack(f"<{emb_dim}f", *pv))

            self.lib.spes_moe_hetero_set_gpu_pct(80)
            best_score = ctypes.c_float(0.0)
            rc = self.lib.spes_moe_train_file(
                os.fsencode(ds_path), os.fsencode(spmoe_path), 10, ctypes.byref(best_score)
            )
            self.assertEqual(rc, 0)
            self.assertGreater(best_score.value, 85.0)
            self.assertTrue(spmoe_path.exists())

            # Verify cross-compatibility: pure ASM libspes_moe.dylib can load checkpoint saved by hetero!
            if self.cpu_lib is not None:
                self.assertEqual(self.cpu_lib.spes_moe_load(os.fsencode(spmoe_path)), 0)
                self.assertEqual(self.cpu_lib.spes_moe_version(), 2)
                self.assertEqual(self.cpu_lib.spes_moe_in_dim(), in_dim)
                x0 = (ctypes.c_float * in_dim)(*samples[n_train][0])
                r_asm, t_asm = ctypes.c_int(), ctypes.c_int()
                r_het, t_het = ctypes.c_int(), ctypes.c_int()
                self.assertEqual(self.cpu_lib.spes_moe_infer_v2(x0, None, None, None, ctypes.byref(r_asm), ctypes.byref(t_asm), None, None), 0)
                self.assertEqual(self.lib.spes_moe_infer_v2(x0, None, None, None, ctypes.byref(r_het), ctypes.byref(t_het), None, None), 0)
                self.assertEqual((r_asm.value, t_asm.value), (r_het.value, t_het.value))


if __name__ == "__main__":
    unittest.main()
