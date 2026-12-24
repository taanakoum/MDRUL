"""Heavy work starts only on a free computer and gives way to other programs."""
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from scripts import run_local  # noqa: E402
from training import resources  # noqa: E402


class Resources(unittest.TestCase):
    def wait(self, readings, limit_s=1000):
        now = [0.0]
        readings = iter(readings)
        return resources.wait(4, 2, limit_s=limit_s, probe=lambda: next(readings), clock=lambda: now[0],
                              sleep=lambda s: now.__setitem__(0, now[0] + s))

    def test_waits_until_memory_and_cores_are_both_free_twice(self):
        busy_cores, busy_memory, free = (9.0, 0.5), (1.0, 7.0), (6.0, 3.0)
        self.assertEqual(self.wait([busy_cores, busy_memory, free, busy_cores, free, (5.0, 4.0)]), (5.0, 4.0))

    def test_gives_up_instead_of_starting_on_a_busy_computer(self):
        with self.assertRaisesRegex(RuntimeError, "computer busy"):
            self.wait([(1.0, 0.5)] * 100, limit_s=300)
        with self.assertRaisesRegex(RuntimeError, "computer busy"):
            self.wait([(1.0, 0.5)], limit_s=0)

    def test_readings_are_plausible(self):
        self.assertTrue(0 < resources.free_memory_gb() < 4096)
        self.assertTrue(-0.5 <= resources.idle_cores(0.5) <= resources.os.cpu_count() + 0.5)

    @unittest.skipUnless(resources.WINDOWS, "Windows priority classes")
    def test_low_priority_reaches_child_processes(self):
        for lower, expected in ((resources.low_priority, 0x4000), (run_local.lowest_priority, 0x40)):
            with self.subTest(lower.__name__):
                self.reaches_child(lower, expected)

    def reaches_child(self, lower, expected):
        k = resources.ctypes.windll.kernel32
        k.GetCurrentProcess.restype = resources.ctypes.c_void_p
        k.GetPriorityClass.argtypes = [resources.ctypes.c_void_p]
        k.SetPriorityClass.argtypes = [resources.ctypes.c_void_p, resources.ctypes.c_ulong]
        me = k.GetCurrentProcess()
        before = k.GetPriorityClass(me)
        try:
            lower()
            child = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
            self.assertEqual((k.GetPriorityClass(me), k.GetPriorityClass(int(child._handle))), (expected, expected))
        finally:
            k.SetPriorityClass(me, before)
        child.kill()
        child.wait()
        child.stdin.close()


class LocalRunner(unittest.TestCase):
    def test_every_start_waits_for_free_resources_and_finished_fits_are_skipped(self):
        from concurrent.futures import ThreadPoolExecutor

        order = []

        def call(arm, k, seed, role, rotations):
            order.append("start")
            return int(k == 2)

        with mock.patch.object(run_local.refit, "config_sha256", lambda *a: "c"), \
                mock.patch.object(run_local.refit, "finished", lambda path, c: "fold3" in str(path)):
            one = run_local.careful(needs=(1, 2), settle_s=0, wait=lambda gb, cores, limit_s: order.append((gb, cores)), call=call,
                                    sleep=lambda s: order.append("settled"))
            with ThreadPoolExecutor(3) as pool:
                codes = list(pool.map(lambda k: one("wp09_A1", k, 0, "inner0", 4), range(4)))
        self.assertEqual(codes, [0, 0, 1, 0])  # a failed fit is reported, a finished one is not repeated
        self.assertEqual(order.count("start"), 3)
        for i in range(0, 9, 3):  # check, start and settle never overlap with another start
            self.assertEqual(order[i], (1, 2))
            self.assertEqual(set(order[i + 1: i + 3]), {"start", "settled"})

    def test_on_a_busy_computer_one_fit_always_runs_and_never_two(self):
        import time
        from concurrent.futures import ThreadPoolExecutor

        now, most, done = [], [], []

        def call(*job):
            now.append(job)
            most.append(len(now))
            time.sleep(0.05)
            now.remove(job)
            done.append(job)
            return 0

        def wait(gb, cores, limit_s, probe):
            end = time.monotonic() + 20
            while probe()[1] < cores:
                self.assertLess(time.monotonic(), end, "no fit started")
                time.sleep(0.005)

        with mock.patch.object(run_local.refit, "config_sha256", lambda *a: "c"), \
                mock.patch.object(run_local.refit, "finished", lambda path, c: False), \
                mock.patch.object(resources, "idle_cores", lambda: 0.0):
            one = run_local.careful(needs=(1, 1), settle_s=0, wait=wait, call=call, always_one=True)
            with ThreadPoolExecutor(3) as pool:
                codes = list(pool.map(lambda k: one("wp09_A1", k, 0, "inner0", 4), range(5)))
        self.assertEqual((codes, max(most), len(done)), ([0] * 5, 1, 5))


class Commands(unittest.TestCase):
    def test_every_command_starts(self):
        """A command that no test starts can be broken unseen: evaluation.stress could not import WP09 (P25)."""
        from concurrent.futures import ThreadPoolExecutor

        files = [p for d in ("data", "evaluation", "models", "scripts", "training") for p in sorted((ROOT / d).glob("*.py"))]
        files = [p for p in files if "__main__" in (t := p.read_text(encoding="utf8")) and "ArgumentParser" in t]
        self.assertGreater(len(files), 8)

        def start(p):
            how = [str(p)] if p.parent.name == "scripts" else ["-m", f"{p.parent.name}.{p.stem}"]
            r = subprocess.run([sys.executable, "-B", "-W", "ignore", *how, "--help"], cwd=ROOT, capture_output=True, text=True)
            return None if r.returncode == 0 else f"{p.name}: {r.stderr.strip().splitlines()[-1]}"
        with ThreadPoolExecutor(3) as pool:
            self.assertEqual([x for x in pool.map(start, files) if x], [])


if __name__ == "__main__":
    unittest.main()
