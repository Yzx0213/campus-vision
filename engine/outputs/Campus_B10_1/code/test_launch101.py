"""Launcher default, focused mode and time checks. Does not open any windows."""
import unittest
from launch101 import initial_options,valid_times
class TestLauncher(unittest.TestCase):
    def test_classroom(self):
        self.assertEqual(initial_options([]),(0,0,0))
    def test_portable(self):
        self.assertEqual(initial_options('--detector detail --ranking trained --gait compare'.split()),(6,0,2))
        self.assertEqual(initial_options('--ranking trained --detector adaptive --gait rerank'.split()),(6,1,1))
    def test_time_fields(self):
        self.assertTrue(valid_times(0.,2.5,300.))
        for key in range(3):
            for n in (float('nan'),float('inf'),float('-inf'),-.01):
                samples=[1.,4.,60.]
                samples[key]=n
                self.assertFalse(valid_times(*samples))
        self.assertFalse(valid_times(0,0,0))
        self.assertFalse(valid_times(0,0,301))
if __name__=='__main__':unittest.main()
