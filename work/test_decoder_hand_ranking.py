import unittest
from unittest.mock import patch

import numpy as np
import torch

from chart_schema_v3 import ALPHABET, BOS, VOCAB_SIZE, parse_chart
from decoder_hand_ranking import DecoderHandRanking, _MAX_PHRASE


class ProbeModel:
    def __init__(self, gap=3.):
        self.gap = gap
        self.prefixes = None
        self.context_calls = 0

    def set_phrase_context(self, window, rendered):
        self.prior = rendered

    def encode_context(self, **inputs):
        self.context_calls += 1
        self.inputs = inputs
        return torch.zeros(1, 2, 3), torch.zeros(1, 2, dtype=torch.bool)

    def decode_events(self, memory, padding, previous, previous_padding):
        self.prefixes = previous['token']
        scores = torch.zeros(*self.prefixes.shape, VOCAB_SIZE)
        scores[..., ALPHABET.index('3') + 3] = self.gap
        return {'token': scores}


def candidate(key, *, focal='1/2'):
    return dict(id=key, events=[
        dict(beat='0', bpm=120, objects=['1h[4:2]']),
        dict(beat='1/4', bpm=120, objects=['2']),
        dict(beat=focal, bpm=120, objects=[key]),
    ])


class DecoderHandRankingTests(unittest.TestCase):
    def ranker(self, model, source=None):
        return DecoderHandRanking(model, np.ones((800,80),np.float32), {},
                                  torch.device('cpu'),14.,5,source)

    def test_ordinary_audio_same_clock_candidates_reorder_using_real_prefix(self):
        model = ProbeModel()
        ranker = self.ranker(model)
        choices = [(0.,candidate('2')),(.03,candidate('3')),(.5,candidate('4'))]
        result = ranker.rank(choices,0.,4.,120.)
        self.assertEqual([row['id'] for _,row in result],['3','2','4'])
        self.assertEqual(result[-1], choices[-1])
        self.assertEqual(model.context_calls,1)
        self.assertEqual(model.prior,[])
        self.assertEqual(model.prefixes[0,0].item(), BOS)
        self.assertNotIn(ALPHABET.index('3')+3, model.prefixes[1,-2:].tolist())
        self.assertEqual(ranker.rank(choices,0.,4.,120.), result)
        self.assertEqual(model.context_calls,1)

    def test_unrelated_clocks_and_low_decoder_contrast_keep_existing_order(self):
        model = ProbeModel(.1)
        ranker = self.ranker(model)
        choices = [(0.,candidate('2')),(.03,candidate('3',focal='3/4'))]
        self.assertIs(ranker.rank(choices,0.,4.,120.), choices)
        self.assertEqual(model.context_calls,0)
        choices[1] = (.03,candidate('3'))
        self.assertIs(ranker.rank(choices,0.,4.,120.), choices)
        self.assertEqual(model.context_calls,1)

    def test_fit_uses_only_the_source_clock_and_the_candidate_geometry(self):
        source = parse_chart('&inote_5=(120){16}8,8,8,,E',5)
        model = ProbeModel()
        ranker = self.ranker(model,source)
        choices = [(0.,candidate('2')),(.03,candidate('3'))]
        self.assertEqual(ranker.rank(choices,0.,.5,120.)[0][1]['id'],'3')
        self.assertEqual(model.prior,[])
        self.assertNotIn(ALPHABET.index('8')+3,model.prefixes[:,-6:].tolist()[0])
        self.assertEqual(ranker.report()['reranked_windows'],1)

    def test_optional_unserializable_and_oversized_candidates_keep_normal_candidates(self):
        model = ProbeModel()
        ranker = self.ranker(model)
        choices = [(-.01,candidate('4')),(0.,candidate('2')),(.03,candidate('3')),(.04,candidate('5'))]
        original = ranker._phrase

        def phase(row, *args):
            if row['id'] == '4':
                raise ValueError('Fixture cannot serialize the optional view')
            if row['id'] == '5':
                return '1' * (_MAX_PHRASE + 1), 0, []
            return original(row,*args)

        with patch.object(ranker,'_phrase',side_effect=phase):
            ranked = ranker.rank(choices,0.,4.,120.)
        scores = {row['id']:score for score,row in ranked}
        self.assertEqual(model.context_calls,1)
        self.assertEqual(scores['4'],-.01)
        self.assertEqual(scores['5'],.04)
        self.assertLess(scores['3'],scores['2'])

    def test_real_local_mert_model_runs_the_shared_memory_and_decoder_probe(self):
        from context_transformer_v4 import MERTModelConfig
        from generate_context_v4 import InferenceTransformer060
        from musical_structure import MULTISCALE_AUDIO_WIDTH

        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,previous_threads)
        torch.set_num_threads(min(4,previous_threads))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(13)
            config = MERTModelConfig(d_model=32,nhead=4,encoder_layers=1,decoder_layers=1,
                                     dim_ff=64,dropout=0.)
            model = InferenceTransformer060(config).eval()
            model.configure('dx',[])
            model.set_section_roles([0])
            model.set_mert_features(np.ones((160,1024),np.float16),np.ones((32,1024),np.float16))
            model.set_mert_bar_features([(0.,2.)])
            ranker = self.ranker(model)
            ranker.common.update(global_audio=torch.zeros(1,8,80),
                                bar_audio=torch.zeros(1,1,MULTISCALE_AUDIO_WIDTH),
                                bar_lengths=torch.tensor([1]))
            choices = [(0.,candidate('2')),(.03,candidate('3'))]
            self.assertEqual(len(ranker.rank(choices,0.,1.,120.)),2)
            self.assertEqual(ranker.report()['windows'],1)
            self.assertEqual(ranker.report()['candidates_compared'],2)


if __name__ == '__main__':
    unittest.main()
