import unittest

import numpy as np

from accent_priority import AccentProfile, FRAMES_PER_SECOND


class AccentPriorityTests(unittest.TestCase):
    def test_sparse_accent_prefers_closer_complete_audio_grid(self):
        audio = np.zeros((400,80), dtype=np.float32)
        audio[round(.5*FRAMES_PER_SECOND),76] = 2.
        profile = AccentProfile(audio,0.,2.,120)
        near = [{'beat':'1', 'bpm':120, 'objects':['1']}]
        far = [{'beat':'2', 'bpm':120, 'objects':['1']}]
        self.assertGreater(profile.grid_cost(far),profile.grid_cost(near))

    def test_fit_scores_real_clock_and_hold_release_without_moving_head(self):
        audio = np.zeros((400,80), dtype=np.float32)
        # The original event is at .75 s in a 240 BPM area. A one-beat
        # Hold reaches the accent at 1 s; the faster chart clock matters.
        audio[round(FRAMES_PER_SECOND),76] = 2.
        clock = ((.75,240.),)
        profile = AccentProfile(audio,0.,2.,120,clock)
        correct = [{'beat':'0', 'bpm':120, 'objects':['1h[4:1]']}]
        long = [{'beat':'0', 'bpm':120, 'objects':['1h[2:1]']}]
        tap = [{'beat':'0', 'bpm':120, 'objects':['1h[1:0]']}]
        self.assertEqual(profile.heads(correct), clock)
        self.assertEqual(profile.heads(tap), clock)
        self.assertLess(profile.configuration_cost(correct),profile.configuration_cost(long))
        self.assertLess(profile.configuration_cost(correct),profile.configuration_cost(tap))
