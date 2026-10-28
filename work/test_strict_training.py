from pathlib import Path
from fractions import Fraction
import tempfile
import unittest
import torch
from chart_schema_v3 import parse_chart,training_windows,ALPHABET,VOCAB_SIZE
from training_constraints import build_constraints,window_constraints
from musical_model import constraint_loss
from strict_generation import generate_with_retry

class StrictTrainingTests(unittest.TestCase):
    def test_hold_state_crosses_window_and_invalid_routes(self):
        cells=parse_chart('&inote_5=(120){4}1h[1:2],,2,3-6[4:1],E',5)
        marks,exemptions=build_constraints(cells)
        windows=list(training_windows(cells,seconds=1))
        later=next(w for w in windows if w['start']=='1')
        chunk={c['start']:c for c in cells if 1<=Fraction(c['start'])<2}
        labels=window_constraints(later,chunk,marks)
        self.assertIn([len(chunk['1']['controls']),ALPHABET.index('1')+3],labels)
        self.assertEqual(exemptions,0)
        self.assertTrue(marks['3/2'])

    def test_conflicting_truth_is_reported_not_contradicted(self):
        cells=parse_chart('&inote_5=(120){4}1h[1:1],1,E',5)
        marks,exemptions=build_constraints(cells)
        self.assertEqual(exemptions,1)
        self.assertEqual(marks['1/2'],[])

    def test_constraint_gradient_reduces_forbidden_mass(self):
        torch.manual_seed(8)
        initial=torch.randn(1,1,VOCAB_SIZE)
        mask=torch.zeros_like(initial,dtype=torch.bool);mask[0,0,5]=True
        target=torch.tensor([4])
        results=[]
        for weight in (0.,.1):
            logits=initial.clone().requires_grad_()
            optimizer=torch.optim.SGD([logits],lr=.3)
            for _ in range(30):
                optimizer.zero_grad()
                loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),target)+weight*constraint_loss(logits,mask)
                loss.backward();optimizer.step()
            results.append(float(logits.detach().softmax(-1)[0,0,5]))
        self.assertLess(results[1],results[0])
        self.assertTrue(torch.isfinite(constraint_loss(initial,torch.zeros_like(mask))))

    def test_real_muri_feedback_regenerates_then_passes(self):
        feedbacks=[]
        def generate(attempt,feedback):
            feedbacks.append(feedback)
            return '&inote_5=(120){4}'+('1h[1:1]/3h[1:1]/5h[1:1],,,,E' if attempt==1 else '1,,,2,,,E')
        with tempfile.TemporaryDirectory() as directory:
            result=generate_with_retry(generate,Path(directory)/'maidata.txt',5,Path(__file__).with_name('muri-checker.json'))
            self.assertTrue(result['passed'],result);self.assertEqual(len(result['attempts']),2)
            self.assertTrue(feedbacks[1]);self.assertTrue(result['reasons'])

    def test_identical_failure_stops_without_publishing(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'maidata.txt'
            result=generate_with_retry(lambda *_:'&inote_5=(120){4}1^1[4:1],E',output,5,Path(__file__).with_name('muri-checker.json'))
            self.assertFalse(result['passed']);self.assertFalse(output.exists())
            self.assertEqual(len(result['attempts']),2)

if __name__=='__main__':unittest.main()
