import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from generation_permits import _PERMIT_CACHE,certify_checkpoint,load_checkpoint_permit,supports,verify_publication,write_publication_receipt


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class GenerationPermitTests(unittest.TestCase):
    def fixture(self,root):
        checkpoint=root/'checkpoint.pt';checkpoint.write_bytes(b'weights')
        planner=root/'planner.pt';planner.write_bytes(b'planner')
        audio=root/'track.mp3';audio.write_bytes(b'audio')
        accepted=root/'accepted.txt';accepted.write_text('&inote_5=(120){4}1,E',encoding='utf-8')
        output=root/'maidata.txt';output.write_bytes(accepted.read_bytes())
        validation=root/'maidata.validation.json'
        validation.write_text(json.dumps({'engine':'MaiMuriDX','passed':True,'sha256':digest(accepted),
            'parse_errors':[],'static_count':0,'dynamic_count':0}),encoding='utf-8')
        composition=root/'composition.json'
        receipt,_=write_publication_receipt(output,audio,validation,{'checkpoint':str(planner),'sha256':digest(planner)},
                                            {'checkpoint':str(checkpoint)},mode='audio',chart_type='dx')
        composition.write_text(json.dumps({'passed':True,'mode':'audio','difficulty':5,'output':str(output),'audio':str(audio),'publication_receipt':str(receipt),
            'quality':{'passed':True,'issues':[],'metrics':{'slides':3}},
            'transformer':{'checkpoint':str(checkpoint),'chart_type':'dx'},
            'attempts':[{'passed':True,'gate':{'passed':True,'output':str(accepted),'report':str(validation)}}]}),encoding='utf-8')
        return checkpoint,planner,audio,output,validation,composition

    def test_checkpoint_requires_exact_certified_capability(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);checkpoint,planner,_,_,_,composition=self.fixture(root)
            certify_checkpoint(checkpoint,planner,[('dx','audio',5,composition)])
            self.assertTrue(load_checkpoint_permit(checkpoint))
            self.assertTrue(supports(checkpoint,planner,'audio','dx',5))
            self.assertFalse(supports(checkpoint,planner,'audio','dx',2))
            self.assertFalse(supports(checkpoint,planner,'fit','dx',5))
            checkpoint.write_bytes(b'tampered')
            self.assertFalse(load_checkpoint_permit(checkpoint))

    def test_unchanged_permit_uses_digest_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);checkpoint,planner,_,_,_,composition=self.fixture(root)
            certify_checkpoint(checkpoint,planner,[('dx','audio',5,composition)]);_PERMIT_CACHE.clear()
            first=load_checkpoint_permit(checkpoint);self.assertTrue(first);self.assertEqual(len(_PERMIT_CACHE),1)
            self.assertIs(first,load_checkpoint_permit(checkpoint));self.assertEqual(len(_PERMIT_CACHE),1)

    def test_publication_receipt_detects_changed_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);checkpoint,planner,audio,output,validation,_=self.fixture(root)
            write_publication_receipt(output,audio,validation,{'checkpoint':str(planner)},
                                      {'checkpoint':str(checkpoint)},mode='audio',chart_type='dx')
            self.assertTrue(verify_publication(output))
            output.write_text('changed',encoding='utf-8')
            self.assertFalse(verify_publication(output))


if __name__=='__main__':unittest.main()
