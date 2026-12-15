"""Regression tests for 2026-12-15 correctness, musicality, and hot-path optimizations."""
from fractions import Fraction as F
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from chart_geometry_v4 import augment_item, map_key
from chart_schema_v3 import ALPHABET, encode
from configuration_fit import configuration_preserving_fit
from generate_mct_v4 import (
    phrase_rhythm_cost,
    phrase_rhythm_profile,
    sequence_plan,
)
from generate_syntax_v3 import choose_audio_events
from hand_flow import Contact, HandFlow, route_effort
from mct_v4_core import HOP, SR, metrics, section_hypotheses
from model_v2 import ChartTransformerV2, ModelConfig
from musical_model import constraint_loss
from section_expression import anchor_section_repeats
from sustain_context_v4 import state_at


class OptimizationRegressions(unittest.TestCase):
    def test_choose_audio_events_survives_bars_beyond_plan_length(self):
        audio = np.zeros((round(8 * SR / HOP), 80), dtype=np.float32)
        audio[::100, 76] = 1.2
        plan = np.zeros((1, 12), dtype=np.float32)
        rhythm = np.zeros((1, 16), dtype=np.float32)
        selected, _ = choose_audio_events(audio, 120.0, 0.0, 13.5, 5, plan, rhythm)
        self.assertTrue(selected)
        self.assertGreater(max(selected), 15)

    def test_constraint_loss_matches_dense_reference_and_gradients(self):
        torch.manual_seed(7)
        logits_a = torch.randn(3, 12, len(ALPHABET) + 3, requires_grad=True)
        logits_b = logits_a.detach().clone().requires_grad_(True)
        forbidden = torch.zeros(3, 12, len(ALPHABET) + 3, dtype=torch.bool)
        forbidden[0, 2, 5] = True
        forbidden[0, 2, 9] = True
        forbidden[2, 7, 14] = True

        fast_loss = constraint_loss(logits_a, forbidden)
        fast_loss.backward()

        probs = logits_b.float().softmax(-1)
        mass = (probs * forbidden).sum(-1)
        ref_loss = -torch.log1p(-mass.clamp(max=1 - 1e-6))[forbidden.any(-1)].mean()
        ref_loss.backward()

        torch.testing.assert_close(fast_loss, ref_loss, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(logits_a.grad, logits_b.grad, rtol=1e-6, atol=1e-6)

    def test_constraint_loss_cuda_preserves_sparse_gradients_and_empty_batches(self):
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        torch.manual_seed(615)
        inputs = torch.randn(3, 23, 46)
        for count in (0, 2, 23):
            cpu = inputs.clone().requires_grad_()
            gpu = inputs.cuda().requires_grad_()
            mask = torch.zeros_like(cpu, dtype=torch.bool)
            mask[:, :count, 4:8] = True
            expected = constraint_loss(cpu, mask)
            actual = constraint_loss(gpu, mask.cuda())
            expected.backward()
            actual.backward()
            torch.testing.assert_close(actual.cpu(), expected)
            torch.testing.assert_close(gpu.grad.cpu(), cpu.grad)

    def test_model_v2_causal_mask_cache_preserves_decode_parity(self):
        torch.manual_seed(11)
        cfg = ModelConfig(d_model=32, nhead=4, encoder_layers=1, decoder_layers=1, dim_ff=64, dropout=0.0)
        model = ChartTransformerV2(cfg).eval()
        memory = torch.randn(2, 10, 32)
        mem_pad = torch.zeros(2, 10, dtype=torch.bool)
        for length in (4, 6, 4):
            prev = {name: torch.zeros(2, length, dtype=torch.long) for name in model.compound_embedding.embeddings}
            with torch.no_grad():
                out1 = model.decode_events(memory, mem_pad, prev)
                out2 = model.decode_events(memory, mem_pad, prev)
            for name in out1:
                torch.testing.assert_close(out1[name], out2[name], rtol=0, atol=0)

    def test_anchor_section_repeats_detects_transposed_chorus(self):
        rate = SR / HOP
        audio = np.zeros((round(24 * rate), 80), dtype=np.float32)
        audio[:, 77] = 0.6
        # Chorus 1: 0..8s on C major pitch class (0), Chorus 2: 16..24s modulated +1 semitone (1)
        for offset_s, pitch in ((0.0, 0), (8.0, 4), (16.0, 1)):
            start = round(offset_s * rate)
            end = round((offset_s + 8.0) * rate)
            audio[start:end, 64 + pitch] = 1.0
        # Distinct attack cadence matches between chorus 1 and chorus 2, differs in verse
        for beat in (0.25, 1.25, 2.25, 3.25, 4.25, 5.25, 6.25, 7.25):
            lo, hi = round(beat * rate), round((beat + 0.08) * rate)
            audio[lo:hi, 76] = 0.8
            lo2, hi2 = round((16.0 + beat) * rate), round((16.08 + beat) * rate)
            audio[lo2:hi2, 76] = 0.8
        for beat in (8.25, 10.25, 12.25, 14.25):
            lo, hi = round(beat * rate), round((beat + 0.08) * rate)
            audio[lo:hi, 76] = 0.8

        labels = [
            dict(label='chorus', start_seconds=0.0, end_seconds=8.0),
            dict(label='verse', start_seconds=8.0, end_seconds=16.0),
            dict(label='chorus', start_seconds=16.0, end_seconds=24.0),
        ]
        segments = [
            dict(start_seconds=i * 4.0, end_seconds=(i + 1) * 4.0, semantic_label=labels[i // 2]['label'])
            for i in range(6)
        ]
        anchor_section_repeats(audio, segments, labels, rate=rate)
        self.assertEqual(segments[4]['repeated_from'], 0)
        self.assertEqual(segments[4]['repeat_evidence'], 'label_phase_acoustics')
        from generate_mct_v4 import _repeat_reference
        from phrase_memory import PhraseMemory
        memory = PhraseMemory(audio, segments, labels, audio[:, 76], rate)
        self.assertNotIn(4, memory.links)
        self.assertEqual(_repeat_reference(segments, 4, memory), 0)
        segments[0]['semantic_label'] = 'verse'
        self.assertIsNone(_repeat_reference(segments, 4, memory))
        segments[4]['repeated_from'] = 5
        self.assertIsNone(_repeat_reference(segments, 4, memory))

    def test_fit_matches_attacks_across_empty_grid_cells(self):
        source = '&inote_5=(120){4}1,2,3,E\n'
        candidate = '&inote_5=(120){8}2,,3,,4,E\n'
        output, report = configuration_preserving_fit(source, candidate, 5)
        self.assertIn('2,3,4,E', output)
        self.assertEqual(report, dict(rotation=1, mirror=False, model_key_match=3))
        with self.assertRaisesRegex(ValueError, 'timing'):
            configuration_preserving_fit(source, candidate.replace('2,,','2,'), 5)

    def test_mask_reuses_storage_across_eval_and_training(self):
        model = ChartTransformerV2(ModelConfig(d_model=32, nhead=4, encoder_layers=1,
                                               decoder_layers=1, dim_ff=64, dropout=0.))
        memory = torch.randn(1, 3, 32)
        padding = torch.zeros(1, 3, dtype=torch.bool)
        def decode(length):
            previous = {name: torch.zeros(1, length, dtype=torch.long)
                        for name in model.compound_embedding.embeddings}
            return model.decode_events(memory, padding, previous)['stop']
        with torch.inference_mode():
            model.eval()
            decode(33)
        mask = model._causal_mask
        self.assertLessEqual(mask.size(0), 64)
        self.assertNotIn('_causal_mask', model.state_dict())
        model.train()
        decode(9).sum().backward()
        self.assertIs(mask, model._causal_mask)
        self.assertIsNotNone(model.heads['stop'].weight.grad)

    def test_dx_reference_cache_preserves_exact_level_and_song_exclusion(self):
        from context_dataset_v4 import ContextDataset
        from reference_context_v4 import REFERENCE_POLICY
        data = object.__new__(ContextDataset)
        data.reference_policy = REFERENCE_POLICY
        data._reference_cache = {}
        target = dict(audio_sha256='song', start='0', chart_type='dx', difficulty=5, level=13.0)
        candidate = dict(target, audio_sha256='other', level=13.4, catalog=dict(status='weak'))
        data.references = {('dx', 5, 134): [candidate]}
        self.assertIs(data.reference(target), candidate)
        self.assertIsNone(data.reference(dict(target, level=12.99)))
        self.assertIsNone(data.reference(dict(target, audio_sha256='other')))
        self.assertIs(data.reference(target), candidate)
        self.assertEqual(len(data._reference_cache), 3)

    def test_phrase_rhythm_profile_prefers_fused_evidence_when_supplied(self):
        audio = np.zeros((round(8 * SR / HOP) + 4, 80), dtype=np.float32)
        evidence = np.zeros(len(audio), dtype=np.float32)
        for sec in (1.0, 3.0, 5.0, 7.0):
            evidence[round(sec * SR / HOP)] = 1.0
        profile = phrase_rhythm_profile(audio, 0.0, 8.0, evidence=evidence)
        self.assertIsNotNone(profile)
        odd = dict(events=[dict(beat=str(b)) for b in (1, 3, 5, 7)])
        even = dict(events=[dict(beat=str(b)) for b in (0, 2, 4, 6)])
        self.assertLess(phrase_rhythm_cost(profile, odd), phrase_rhythm_cost(profile, even))

    def test_sequence_plan_skips_immediate_transition_risk_across_silence(self):
        risk_calls = []

        def make_row(rid, note):
            events = [dict(beat='0', bpm=120.0, objects=[note])]
            st = metrics(events, 8)
            return dict(id=rid, song='s', motif=f'm_{rid}', y=np.asarray(st['vector'], dtype=np.float32),
                        stats=st, events=events)

        r1, r2 = make_row(1, '1'), make_row(2, '5')
        segments = [
            dict(start_seconds=0.0, end_seconds=4.0, bpm=120.0, begin_beat=0),
            dict(start_seconds=4.0, end_seconds=8.0, bpm=120.0, begin_beat=8, silence=True),
            dict(start_seconds=8.0, end_seconds=12.0, bpm=120.0, begin_beat=16),
        ]

        def track_risk(a, b):
            risk_calls.append((a['id'], b['id']))
            return 1.0

        composer = SimpleNamespace(
            band=None, chart_type='dx', ys=np.ones(16),
            transition_risk=track_risk,
            shortlist=lambda a, s, e, b, **kw: ([(0.0, r1 if s == 0.0 else r2)], np.zeros(16)),
        )
        path, _ = sequence_plan(composer, np.zeros((10, 80)), segments, {}, 1)
        self.assertEqual([r['id'] if r else None for r in path], [1, None, 2])
        self.assertEqual(risk_calls, [])
        sequence_plan(composer, np.zeros((10, 80)), [segments[0], segments[2]], {}, 1)
        self.assertEqual(risk_calls, [])

    def test_training_score_keeps_original_contact_thresholds(self):
        from hand_flow import _route_effort
        timeline = tuple(Contact(t, t, key, key, True)
                         for t, key in [(1., '1'), (1., '8'), (1.65, '2'), (1.65, '7')])
        self.assertEqual(route_effort(timeline), _route_effort(timeline, False, False))

    def test_hand_flow_timeline_normalization_shares_cache_and_sustain_state_at(self):
        base = (Contact(0.0, 0.0, '1', '1', True), Contact(0.25, 0.5, '2', '2', True))
        shifted = tuple(Contact(c.begin + 32.0, c.release + 32.0, c.start, c.end, c.attack) for c in base)
        self.assertAlmostEqual(route_effort(base, performance=True), route_effort(shifted, performance=True), places=9)

        vec = np.zeros(24, dtype=np.float32)
        vec[0] = 1.0
        actions = [(F(1), F(3), F(1), vec), (F(2), F(5), F(2), vec)]
        st0, n0, _ = state_at(actions, F(1))
        st1, n1, _ = state_at(actions, F(2))
        self.assertEqual((n0, n1), (0, 1))
        self.assertEqual(st1.shape, (1, 24))

    def test_encode_lookup_augment_sustain_and_empty_fit_guard(self):
        ids = encode('12h[4:1]/5')
        self.assertEqual(len(ids), len('12h[4:1]/5') + 1)
        s = np.arange(24, dtype=np.float32)[None, :]
        aug = augment_item({'tokens': ids, 'prior_phrase': [], 'reference_phrase': [],
                            'forbidden_tokens': [], 'sustain_state': s}, 2, True)
        self.assertAlmostEqual(aug['sustain_state'][0, 3 + map_key(1, 2, True) - 1], s[0, 3])
        with self.assertRaisesRegex(ValueError, 'Empty chart|不能为空'):
            configuration_preserving_fit('', '&inote_5=(120){4}1,E', 5)


if __name__ == '__main__':
    unittest.main()
