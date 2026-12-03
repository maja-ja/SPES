import ctypes
import math
import os
import random
import struct
import tempfile
import time
import unittest
from pathlib import Path

SPES_ROOT = Path(__file__).resolve().parents[1]
DYLIB_PATH = SPES_ROOT / "build" / "libspes_moe.dylib"


def _load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(DYLIB_PATH))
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


@unittest.skipUnless(DYLIB_PATH.exists(), "build/libspes_moe.dylib not built")
class TestSpesMoeStageA0(unittest.TestCase):
    def setUp(self) -> None:
        self.lib = _load_lib()

    def tearDown(self) -> None:
        self.lib.spes_moe_free()

    def test_dynamic_dims_save_load_infer_and_latency(self) -> None:
        in_dim = 32
        n_cls = 4
        n_train = 96
        n_test = 24
        rng = random.Random(1234)

        samples = []
        for idx in range(n_train + n_test):
            cls = idx % n_cls
            vec = [rng.gauss(0.0, 0.15) for _ in range(in_dim)]
            for k in range(4):
                vec[cls * 8 + k] += 1.0
            norm = math.sqrt(sum(v * v for v in vec))
            vec = [v / norm for v in vec]
            samples.append((vec, cls))

        with tempfile.TemporaryDirectory() as tmp:
            ds_path = Path(tmp) / "dyn_32.bin"
            spmoe_path = Path(tmp) / "dyn_32.spmoe"
            with open(ds_path, "wb") as f:
                f.write(struct.pack("<4I", n_train, n_test, in_dim, n_cls))
                for vec, _ in samples:
                    f.write(struct.pack(f"<{in_dim}f", *vec))
                for _, cls in samples:
                    f.write(struct.pack("<I", cls))

            best_acc = ctypes.c_float(0.0)
            rc = self.lib.spes_moe_train_file(
                os.fsencode(ds_path),
                os.fsencode(spmoe_path),
                10,
                ctypes.byref(best_acc),
            )
            self.assertEqual(rc, 0)
            self.assertTrue(spmoe_path.exists())
            self.assertGreater(best_acc.value, 50.0)

            test_vectors = samples[n_train:]
            before = []
            probs = (ctypes.c_float * n_cls)()
            e1 = ctypes.c_int()
            e2 = ctypes.c_int()
            for vec, _ in test_vectors:
                x_arr = (ctypes.c_float * in_dim)(*vec)
                pred = self.lib.spes_moe_infer(
                    x_arr, probs, ctypes.byref(e1), ctypes.byref(e2)
                )
                self.assertGreaterEqual(pred, 0)
                before.append((pred, e1.value, e2.value, list(probs)))

            self.lib.spes_moe_free()
            self.assertEqual(self.lib.spes_moe_in_dim(), 0)
            self.assertEqual(self.lib.spes_moe_n_classes(), 0)

            self.assertEqual(self.lib.spes_moe_load(os.fsencode(spmoe_path)), 0)
            self.assertEqual(self.lib.spes_moe_in_dim(), in_dim)
            self.assertEqual(self.lib.spes_moe_n_classes(), n_cls)
            self.assertEqual(self.lib.spes_moe_n_experts(), 16)

            max_diff = 0.0
            for (vec, _), (pred0, e1_0, e2_0, probs0) in zip(test_vectors, before):
                x_arr = (ctypes.c_float * in_dim)(*vec)
                pred = self.lib.spes_moe_infer(
                    x_arr, probs, ctypes.byref(e1), ctypes.byref(e2)
                )
                self.assertEqual(pred, pred0)
                self.assertEqual(e1.value, e1_0)
                self.assertEqual(e2.value, e2_0)
                for a, b in zip(probs0, probs):
                    max_diff = max(max_diff, abs(a - b))
            self.assertLess(max_diff, 1e-5)

            x_arr = (ctypes.c_float * in_dim)(*test_vectors[0][0])
            t0 = time.perf_counter()
            for _ in range(100):
                self.lib.spes_moe_infer(x_arr, probs, None, None)
            avg_ms = (time.perf_counter() - t0) * 1000.0 / 100.0
            self.assertLess(avg_ms, 5.0)

    def test_method_router_checkpoint_and_real_inference(self) -> None:
        ds_path = SPES_ROOT / "data" / "method_2048.bin"
        spmoe_path = SPES_ROOT / "data" / "method_router.spmoe"
        if not (ds_path.exists() and spmoe_path.exists()):
            self.skipTest("method_2048.bin or method_router.spmoe missing")

        size_bytes = spmoe_path.stat().st_size
        self.assertLessEqual(size_bytes, 32 * 1024 * 1024)

        with open(spmoe_path, "rb") as f:
            hdr = struct.unpack("<8If7I", f.read(64))
        saved_best_acc = hdr[8]

        self.assertEqual(self.lib.spes_moe_load(os.fsencode(spmoe_path)), 0)
        in_dim = self.lib.spes_moe_in_dim()
        n_cls = self.lib.spes_moe_n_classes()
        self.assertEqual(in_dim, 2048)
        self.assertEqual(n_cls, 12)

        with open(ds_path, "rb") as f:
            n_train, n_test, _, _ = struct.unpack("<4I", f.read(16))
            f.seek(16 + n_train * in_dim * 4)
            x_test_raw = f.read(n_test * in_dim * 4)
            f.seek(16 + (n_train + n_test) * in_dim * 4 + n_train * 4)
            y_test = struct.unpack(f"<{n_test}I", f.read(n_test * 4))

        probs = (ctypes.c_float * n_cls)()
        e1 = ctypes.c_int()
        e2 = ctypes.c_int()
        correct = 0
        latencies_ms = []
        for i in range(n_test):
            vec = struct.unpack_from(f"<{in_dim}f", x_test_raw, i * in_dim * 4)
            x_arr = (ctypes.c_float * in_dim)(*vec)
            t0 = time.perf_counter()
            pred = self.lib.spes_moe_infer(
                x_arr, probs, ctypes.byref(e1), ctypes.byref(e2)
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            self.assertGreaterEqual(e1.value, 0)
            self.assertLess(e1.value, 16)
            self.assertGreaterEqual(e2.value, 0)
            self.assertLess(e2.value, 16)
            self.assertNotEqual(e1.value, e2.value)
            if pred == y_test[i]:
                correct += 1

        eval_acc = correct * 100.0 / n_test
        self.assertAlmostEqual(eval_acc, saved_best_acc, places=2)
        latencies_ms.sort()
        median_ms = latencies_ms[len(latencies_ms) // 2]
        self.assertLess(median_ms, 5.0)

    def test_v2_multihead_save_load_and_track_a_router(self) -> None:
        in_dim = 32
        n_risk = 3
        n_tag = 4
        emb_dim = 16
        n_train = 64
        n_test = 16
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
            vec[r * 4] += 1.0
            vec[16 + t * 3] += 1.0
            nrm = math.sqrt(sum(v * v for v in vec))
            vec = [v / nrm for v in vec]
            samples.append((vec, r, t, protos[t]))

        with tempfile.TemporaryDirectory() as tmp:
            ds_path = Path(tmp) / "v2.spbin2"
            spmoe_path = Path(tmp) / "v2.spmoe"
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

            best_score = ctypes.c_float(0.0)
            self.assertEqual(
                self.lib.spes_moe_train_file(os.fsencode(ds_path), os.fsencode(spmoe_path), 10, ctypes.byref(best_score)),
                0,
            )
            self.assertGreater(best_score.value, 85.0)
            self.assertEqual(self.lib.spes_moe_version(), 2)
            self.assertEqual(self.lib.spes_moe_n_tags(), n_tag)
            self.assertEqual(self.lib.spes_moe_embed_dim(), emb_dim)

            rp = (ctypes.c_float * n_risk)()
            tp = (ctypes.c_float * n_tag)()
            emb = (ctypes.c_float * emb_dim)()
            rc, tc = ctypes.c_int(), ctypes.c_int()
            vec0 = (ctypes.c_float * in_dim)(*samples[n_train][0])
            self.assertEqual(self.lib.spes_moe_infer_v2(vec0, rp, tp, emb, ctypes.byref(rc), ctypes.byref(tc), None, None), 0)
            emb_norm = math.sqrt(sum(emb[k] * emb[k] for k in range(emb_dim)))
            self.assertAlmostEqual(emb_norm, 1.0, places=4)
            snap = (rc.value, tc.value, list(rp), list(tp), list(emb))

            self.lib.spes_moe_free()
            self.assertEqual(self.lib.spes_moe_load(os.fsencode(spmoe_path)), 0)
            self.assertEqual(self.lib.spes_moe_infer_v2(vec0, rp, tp, emb, ctypes.byref(rc), ctypes.byref(tc), None, None), 0)
            self.assertEqual((rc.value, tc.value), snap[:2])
            max_diff = max(
                *(abs(a - b) for a, b in zip(snap[2], rp)),
                *(abs(a - b) for a, b in zip(snap[3], tp)),
                *(abs(a - b) for a, b in zip(snap[4], emb)),
            )
            self.assertLess(max_diff, 1e-5)

        ds_real = SPES_ROOT / "data" / "track_a_router_2048.bin"
        spmoe_real = SPES_ROOT / "data" / "track_a_router.spmoe"
        if ds_real.exists() and spmoe_real.exists():
            self.assertLessEqual(spmoe_real.stat().st_size, 32 * 1024 * 1024)
            self.assertEqual(self.lib.spes_moe_load(os.fsencode(spmoe_real)), 0)
            self.assertEqual(self.lib.spes_moe_version(), 2)
            self.assertEqual(self.lib.spes_moe_in_dim(), 2048)
            self.assertEqual(self.lib.spes_moe_n_classes(), 8)
            self.assertEqual(self.lib.spes_moe_n_tags(), 12)
            self.assertEqual(self.lib.spes_moe_embed_dim(), 128)

            with open(ds_real, "rb") as f:
                magic, ver, nt, nte, dim, nr, ntg, edim = struct.unpack("<8I", f.read(32))
                self.assertEqual(magic, 0x32425053)
                n_all = nt + nte
                f.seek(32 + nt * dim * 4)
                x_raw = f.read(nte * dim * 4)
                f.seek(32 + n_all * dim * 4 + nt * 4)
                y_r = struct.unpack(f"<{nte}I", f.read(nte * 4))
                f.seek(32 + n_all * dim * 4 + n_all * 4 + nt * 4)
                y_t = struct.unpack(f"<{nte}I", f.read(nte * 4))
                f.seek(32 + n_all * dim * 4 + 2 * n_all * 4 + nt * edim * 4)
                y_e = f.read(nte * edim * 4)

            rp = (ctypes.c_float * nr)()
            tp = (ctypes.c_float * ntg)()
            emb = (ctypes.c_float * edim)()
            rc, tc = ctypes.c_int(), ctypes.c_int()
            r_ok, t_ok, high_risk_miss = 0, 0, 0
            cos_sum = 0.0
            ts = []
            for i in range(nte):
                x_arr = (ctypes.c_float * dim)(*struct.unpack_from(f"<{dim}f", x_raw, i * dim * 4))
                t_e = struct.unpack_from(f"<{edim}f", y_e, i * edim * 4)
                t0 = time.perf_counter()
                self.assertEqual(self.lib.spes_moe_infer_v2(x_arr, rp, tp, emb, ctypes.byref(rc), ctypes.byref(tc), None, None), 0)
                ts.append((time.perf_counter() - t0) * 1000.0)
                if rc.value == y_r[i]:
                    r_ok += 1
                elif y_r[i] in (6, 7):
                    high_risk_miss += 1
                if tc.value == y_t[i]:
                    t_ok += 1
                cos_sum += sum(emb[k] * t_e[k] for k in range(edim))

            self.assertEqual(high_risk_miss, 0)
            self.assertGreaterEqual(r_ok * 100.0 / nte, 92.0)
            self.assertGreaterEqual(t_ok * 100.0 / nte, 92.0)
            self.assertGreaterEqual(cos_sum / nte, 0.80)
            ts.sort()
            self.assertLess(ts[len(ts) // 2], 5.0)


if __name__ == "__main__":
    unittest.main()
