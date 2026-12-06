import csv
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay_csv_3d import FIELDS, at_time, load_csv, reconstruct, world_xy_velocity


class ReconstructionTests(unittest.TestCase):
    def test_straight_and_circle(self):
        for rate in (0, .2):
            with self.subTest(rate=rate):
                end = reconstruct([(i*.02, 0, 0, rate, 10, 0) for i in range(501)])[-1]
                expected = (100, 0) if rate == 0 else (50*math.sin(2), 50*(1-math.cos(2)))
                self.assertLess(math.hypot(end[1]-expected[0], end[2]-expected[1]), .001)

    def test_lateral_motion(self):
        end = reconstruct([(i*.02, 0, 0, 0, 0, 2) for i in range(501)])[-1]
        self.assertAlmostEqual(end[1], 0)
        self.assertAlmostEqual(end[2], 20)

    def test_pitch_change_at_constant_heading(self):
        end = reconstruct([(i*.02, .3, .01*i*.02, -.01*math.sin(.3), 0, 0)
                           for i in range(501)])[-1]
        self.assertAlmostEqual(end[3], 0, places=10)

    def test_tilted_projection(self):
        r, p, y = .2, -.1, .7
        fx, fy = math.cos(y)*math.cos(p), math.sin(y)*math.cos(p)
        lx = math.cos(y)*math.sin(p)*math.sin(r)-math.sin(y)*math.cos(r)
        ly = math.sin(y)*math.sin(p)*math.sin(r)+math.cos(y)*math.cos(r)
        vx, vy = world_xy_velocity(r, p, y, fx*8+fy*3, lx*8+ly*3)
        self.assertAlmostEqual(vx, 8)
        self.assertAlmostEqual(vy, 3)

    def write_csv(self, directory, headers, rows):
        path = Path(directory) / 'data.csv'
        with path.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(headers)
            writer.writerows(rows)
        return path

    def test_five_only_csv_and_ignore_other_motion(self):
        with tempfile.TemporaryDirectory() as directory:
            five = self.write_csv(directory, FIELDS, [(0, 0, 0, 10, 0)] * 3)
            expected = reconstruct(load_csv(five))
            full = self.write_csv(directory, (*FIELDS, 'x_m', 'heading'),
                                  [(0, 0, 0, 10, 0, 'not used', 'not used')] * 3)
            self.assertEqual(reconstruct(load_csv(full)), expected)
            self.assertAlmostEqual(expected[-1][1], .4)

    def test_bad_inputs(self):
        cases = [
            (FIELDS, [(0, 0, 0, 0, 0)]),
            (FIELDS, [(0, 0, 0, float('nan'), 0)] * 2),
            (FIELDS, [(0, math.pi/2, 0, 0, 0)] * 2),
            ((*FIELDS, 'time_s'), [(0, 0, 0, 1, 0, 0)] * 2),
            (('wrong',), [(0,), (0,)]),
        ]
        with tempfile.TemporaryDirectory() as directory:
            for headers, rows in cases:
                with self.subTest(headers=headers, rows=rows):
                    with self.assertRaises(ValueError):
                        load_csv(self.write_csv(directory, headers, rows))

    def test_interpolation(self):
        samples = [(0, 0, 0, 0, 10, 0), (1, 0, 0, 0, 10, 0)]
        states, pose = at_time(samples, reconstruct(samples), [0, 1], .5)
        self.assertAlmostEqual(pose[0], 5)
        self.assertEqual(states[3], 10)


if __name__ == '__main__':
    unittest.main()
