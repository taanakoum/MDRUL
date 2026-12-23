"""Heavy work starts only on a free computer and gives way to other programs."""
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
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
        k = resources.ctypes.windll.kernel32
        k.GetCurrentProcess.restype = resources.ctypes.c_void_p
        k.GetPriorityClass.argtypes = [resources.ctypes.c_void_p]
        k.SetPriorityClass.argtypes = [resources.ctypes.c_void_p, resources.ctypes.c_ulong]
        me = k.GetCurrentProcess()
        before = k.GetPriorityClass(me)
        try:
            resources.low_priority()
            child = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
            self.assertEqual((k.GetPriorityClass(me), k.GetPriorityClass(int(child._handle))), (0x4000, 0x4000))
        finally:
            k.SetPriorityClass(me, before)
        child.kill()
        child.wait()
        child.stdin.close()


if __name__ == "__main__":
    unittest.main()
