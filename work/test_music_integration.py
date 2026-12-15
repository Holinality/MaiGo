"""Small integration checks. Never load a chart model or produce a chart."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np

from generate_mct_v4 import Composer
from label_music import evidence, write_labels
from mct_v4_core import metrics
from music_label_view import render_label_html
from music_labels import cached_stems, STEM_POLICY
from tempo_playability import TempoGuard
from test_music_arrangement import timeline, plan_for, phrase, BEATS, RHYTHM


class MusicIntegrationTests(unittest.TestCase):
    def test_when_boost_is_independent_of_audit_and_does_not_create_peaks(self):
        signal = timeline()
        original = signal.onsets.copy()
        plan = plan_for(signal)
        weighted = plan.when_evidence()
        self.assertGreater(weighted[196],original[196])
        np.testing.assert_array_equal(signal.onsets,original)
        np.testing.assert_array_equal(np.nonzero(weighted),np.nonzero(original))
        plan.segments[0]['when_beats'] = BEATS
        plan.bind_clocks()
        np.testing.assert_allclose([g.cue.seconds for g in plan.fixed[0]], [1.,1.36,1.72,1.96],rtol=0,atol=1e-12)

    def test_target_changes_for_percussion_only(self):
        stems = np.zeros((400,10),np.float32)
        for frame,_ in RHYTHM:
            stems[frame,0:3] = 1.
        plan = plan_for(timeline(stems=stems))
        prior = np.full(16,.08)
        adjusted = plan.target(prior,1.)
        self.assertLess(adjusted[4],prior[4])
        self.assertGreater(adjusted[8],prior[8])
        self.assertEqual(adjusted[5],prior[5])
        np.testing.assert_array_equal(prior,plan_for(timeline(energy=0.)).target(prior,1.))
        np.testing.assert_array_equal(prior,np.full(16,.08))

    def test_shortlist_retains_source_and_adds_an_accented_option_before_audit(self):
        plan = plan_for(timeline(),BEATS)
        guard = TempoGuard(plan.segments,13.5)
        row = phrase()
        stats = metrics(row['events'],row['beats'])
        target = np.array(stats['vector'])
        row.update(stats=stats,y=target,song='mock',level=13.5,bpm=125,motif='x')
        composer = SimpleNamespace(music_plan=plan,tempo_guard=guard,rows=[row],
                                   ys=np.ones(16),y=target[None,:],level=13.5,risks=np.zeros(1),
                                   risk_weight=0,transformer=None,band=None,chart_type='dx',
                                   strain_limits=np.array([8,35]),target=lambda *args:target)
        choices,_ = Composer.shortlist(composer,None,1.,2.92,125,locked_beats=BEATS)
        self.assertTrue(any(r['id']=='donor' for _,r in choices))
        marked = [r for _,r in choices if r.get('music_accent')]
        self.assertTrue(marked)
        self.assertTrue(all(guard.fits(0,r,125) for r in marked))
        self.assertLess(plan.cost(0,marked[0]),plan.cost(0,row))

    def test_render_escapes_local_metadata_and_special_characters(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            audio=root/'song #1.mp3'
            audio.touch()
            labels=plan_for(timeline()).labels('audio','test')
            labels['test']='</script><script>attack()</script>'
            html=render_label_html(labels,audio,root/'view'/'report.html').read_text('utf8')
            self.assertIn('../song%20%231.mp3',html)
            self.assertNotIn('<script>attack()',html)
            self.assertNotIn('{REPORT_JSON}',html)

    def test_optional_player_failure_keeps_labels_and_standalone_mode_surfaces_error(self):
        with TemporaryDirectory() as tmp, patch('music_label_view.render_label_html',side_effect=OSError('busy')):
            folder = Path(tmp)
            args = (plan_for(timeline()),'audio','hash',{},'manual',folder/'song.wav',folder)
            with self.assertWarns(RuntimeWarning):
                info = write_labels(*args)
            self.assertTrue(Path(info['report']).is_file())
            self.assertEqual(Path(info['report']).suffix,'.json')
            with self.assertRaises(OSError):
                write_labels(*args,require_html=True)

    def test_manual_sections_protect_against_misaligned_and_invalid_stem_cache(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            markup = root/'manual.json'
            markup.write_text('[{"label":"verse","start":0,"end":1}]',encoding='utf8')
            spec = np.zeros((4,60,81),np.float32)
            bad = cached_stems(root,'id',spec)
            with patch('structure_analyzer_v041.ensure_stems',return_value=bad):
                with self.assertWarns(RuntimeWarning):
                    spans,_,_,stems = evidence(root/'a.mp3',1.,markup,'cpu',cache=root)
            self.assertIsNone(stems)
            self.assertEqual(spans[0]['label'],'verse')
            path = root/f'id.{STEM_POLICY}.npy'
            path.write_bytes(b'broken')
            self.assertIsNone(cached_stems(root,'id'))
            with path.open('wb') as out:
                np.savez(out,unrelated=bad)
            self.assertIsNone(cached_stems(root,'id'))
            np.save(path,np.full((100,10),np.nan,dtype=np.float32))
            self.assertIsNone(cached_stems(root,'id'))


if __name__=='__main__':
    unittest.main()
