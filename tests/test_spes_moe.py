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


if __name__ == "__main__":
    unittest.main()
