import unittest
import torch
from context_training_loss import (structure_objectives, configuration_objectives,
    audio_transition_loss,audio_counterfactual_loss,displaced_bar_audio,context_loss,
    cross_song_plan_diversity,mert_chart_alignment_loss)
from context_objective_version import OBJECTIVE_VERSION,LEGACY_OBJECTIVE_VERSION
from chart_schema_v3 import VOCAB_SIZE

class StructureTests(unittest.TestCase):
    def test_mert_bar_probe_is_supervised_by_the_real_chart_plan(self):
        expected=torch.zeros(1,4,12);expected[:,:,0]=torch.arange(4.)
        rhythm=torch.zeros(1,4,16);rhythm[:,:,0]=1.
        probe=torch.zeros(1,4,12,requires_grad=True)
        logits=torch.zeros(1,4,16,requires_grad=True)
        valid=torch.ones(1,4,dtype=torch.bool)
        plan,beat=mert_chart_alignment_loss(
            probe,logits,expected,rhythm,valid)
        self.assertGreater(float(plan),0)
        self.assertGreater(float(beat),0)
        (plan+beat).backward()
        self.assertGreater(float(probe.grad.abs().sum()),0)
        self.assertGreater(float(logits.grad.abs().sum()),0)

    def test_mert_counterfactual_penalizes_wrong_chart_association(self):
        plan=torch.zeros(1,4,12);plan[:,:,0]=torch.arange(4.)
        rhythm=torch.zeros(1,4,16);rhythm[:,:,0]=1.
        predictions=dict(token=torch.zeros(1,2,VOCAB_SIZE),
                         plan=plan.clone(),rhythm=rhythm.clone(),
                         mert_plan=plan.clone(),mert_rhythm=rhythm.clone())
        args=dict(target=torch.ones(1,2,dtype=torch.long),plan_target=plan,
                  rhythm_target=rhythm,plan_valid=torch.ones(1,4,dtype=torch.bool))
        baseline,parts=context_loss(predictions,**args)
        flagged,flagged_parts=context_loss(
            predictions,**args,counterfactual_mert_plan=plan+.01,
            counterfactual_mert_different=torch.tensor([True]))
        self.assertGreater(float(flagged),float(baseline))
        self.assertGreater(flagged_parts['mert_counterfactual'],0)
        self.assertEqual(parts['mert_counterfactual'],0)

    def test_cross_song_diversity_detects_collapsed_plans(self):
        quiet=torch.zeros(12);busy=torch.zeros(12);busy[0]=1.;busy[2]=.4
        group=('dx',5,13.5)
        matched=cross_song_plan_diversity([(group,'one',quiet,quiet),(group,'two',busy,busy)])
        collapsed=cross_song_plan_diversity([(group,'one',quiet,quiet),(group,'two',quiet,busy)])
        self.assertEqual(matched['pairs'],1)
        self.assertAlmostEqual(matched['ratio'],1.)
        self.assertAlmostEqual(collapsed['ratio'],0.)
        self.assertEqual(cross_song_plan_diversity([(group,'one',quiet,quiet)])['ratio'],None)

    def test_legacy_resume_keeps_exact_old_objective(self):
        plan=torch.zeros(1,4,12);plan[0,:,0]=torch.tensor([.1,.2,.4,.8])
        predictions=dict(token=torch.zeros(1,2,VOCAB_SIZE),plan=plan,
                         rhythm=torch.zeros(1,4,16))
        args=dict(target=torch.ones(1,2,dtype=torch.long),plan_target=torch.zeros_like(plan),
                  rhythm_target=torch.zeros(1,4,16),plan_valid=torch.ones(1,4,dtype=torch.bool))
        original,_=context_loss(predictions,**args,objective_version=LEGACY_OBJECTIVE_VERSION)
        with_audio,_=context_loss(predictions,**args,objective_version=LEGACY_OBJECTIVE_VERSION,
            bar_audio=torch.randn(1,4,80),counterfactual_plan=plan,
            counterfactual_different=torch.tensor([True]))
        modern,_=context_loss(predictions,**args,objective_version=OBJECTIVE_VERSION,
            bar_audio=torch.randn(1,4,80),counterfactual_plan=plan,
            counterfactual_different=torch.tensor([True]))
        self.assertEqual(float(original),float(with_audio))
        self.assertGreater(float(modern),float(original))

    def test_audio_transition_uses_official_direction_not_loudness_rule(self):
        audio=torch.zeros(1,4,80);audio[0,2,76]=4
        target=torch.zeros(1,4,12);target[0,:,0]=torch.tensor([.3,.3,.1,.1])
        valid=torch.ones(1,4,dtype=torch.bool)
        flat=torch.zeros_like(target,requires_grad=True)
        loss=audio_transition_loss(flat,target,audio,valid)
        loss.backward()
        self.assertGreater(float(loss),0)
        self.assertTrue(torch.isfinite(flat.grad).all())
        self.assertEqual(float(audio_transition_loss(target,target,audio,valid)),0)
        # A quieting official chart is not relabelled as a buildup.
        self.assertGreater(float(audio_transition_loss(target.flip(1),target,audio,valid)),0)

    def test_counterfactual_requires_correct_audio_to_help(self):
        target=torch.zeros(1,4,12);target[0,:,0]=torch.tensor([0.,1.,2.,3.])
        real=target.clone().requires_grad_();fake=target.flip(1).clone().requires_grad_()
        valid=torch.ones(1,4,dtype=torch.bool);different=torch.tensor([True])
        self.assertEqual(float(audio_counterfactual_loss(real,fake,target,valid,different)),0)
        wrong=target.flip(1).clone().requires_grad_()
        loss=audio_counterfactual_loss(wrong,target,target,valid,different)
        self.assertGreater(float(loss),0);loss.backward()
        self.assertTrue(torch.isfinite(wrong.grad).all())
        self.assertEqual(float(audio_counterfactual_loss(wrong,target,target,valid,~different)),0)

    def test_audio_displacement_preserves_padding_and_detects_flat_input(self):
        bars=torch.zeros(2,6,80);bars[0,:4,76]=torch.arange(4.)
        shifted,different=displaced_bar_audio(bars,torch.tensor([4,4]))
        self.assertEqual(different.tolist(),[True,False])
        self.assertTrue(torch.equal(shifted[0,4:],bars[0,4:]))
        self.assertEqual(shifted[0,:4,76].tolist(),[2.,3.,0.,1.])

    def test_saved_transformer_parameters_are_not_test_defaults(self):
        from mct_v4_dashboard import transformer_execution_settings
        saved=dict(batch_size=3,gradient_accumulation=7,num_workers=5,compile=True,epochs=23)
        before=saved.copy();result=transformer_execution_settings(saved)
        self.assertEqual(result,dict(batch_size=3,gradient_accumulation=7,num_workers=5,compile=True))
        self.assertEqual(saved,before)

    def test_best_checkpoint_is_preferred_for_finetune(self):
        from mct_v4_dashboard import select_finetune_checkpoint
        candidates=[dict(path='latest.pt',saved_at=30,updates=30),
                    dict(path='best.pt',saved_at=10,updates=10,is_best=True)]
        self.assertEqual(select_finetune_checkpoint(candidates)['path'],'best.pt')
    def test_negative_rates_and_shares_receive_recovery_gradient(self):
        from context_training_loss import plan_domain_loss
        p=torch.full((1,4,12),-.2,requires_grad=True)
        loss=plan_domain_loss(p,torch.ones(1,4,dtype=torch.bool));loss.backward()
        self.assertGreater(float(loss.detach()),0)
        self.assertTrue((p.grad<0).all())
    def test_family_budget_detects_missing_slides_and_recovers_gradient(self):
        t=torch.zeros(1,16,12);t[:,:,:2]=torch.log1p(torch.tensor(2.));t[:,:,2]=.2
        p=t.clone();p[:,:,2]=0;p.requires_grad_();v=torch.ones(1,16,dtype=torch.bool)
        loss,_=configuration_objectives(p,t,v);loss.backward()
        self.assertGreater(float(loss),0)
        self.assertLess(float(p.grad[:,:,2].sum()),0)
        self.assertEqual(float(sum(configuration_objectives(t,t,v))),0)

    def test_family_placement_and_order_not_only_global_totals(self):
        t=torch.zeros(1,16,12);t[:,:,:2]=1;t[:,:8,2]=.4;t[:,8:,3]=.4
        p=t.flip(1);v=torch.ones(1,16,dtype=torch.bool)
        budget,relation=configuration_objectives(p,t,v)
        self.assertGreater(float(budget),0);self.assertGreater(float(relation),0)

    def test_configuration_padding_and_empty_batch(self):
        p=torch.randn(2,9,12,requires_grad=True);t=torch.zeros_like(p);v=torch.zeros(2,9,dtype=torch.bool)
        loss=sum(configuration_objectives(p,t,v));loss.backward()
        self.assertEqual(float(loss),0);self.assertTrue(torch.isfinite(p.grad).all())
        v[:,0:3]=True
        a=sum(configuration_objectives(p,t,v));q=p.detach().clone();q[:,3:]=100
        b=sum(configuration_objectives(q,t,v));self.assertAlmostEqual(float(a),float(b),places=5)

    def test_reversed_dynamics_are_penalized(self):
        target=torch.zeros(1,4,12);target[0,:,0]=torch.tensor([.2,.4,1.,2.])
        valid=torch.ones(1,4,dtype=torch.bool)
        good,_,_=structure_objectives(target,target,valid)
        bad,_,_=structure_objectives(target.flip(1),target,valid)
        self.assertEqual(float(good),0)
        self.assertGreater(float(bad),0)

    def test_padding_and_empty_targets_finite(self):
        p=torch.randn(2,5,12,requires_grad=True)
        t=torch.zeros_like(p);v=torch.zeros(2,5,dtype=torch.bool)
        loss=sum(structure_objectives(p,t,v));loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(float(loss),0)

    def test_whole_song_budget_is_not_scale_invariant(self):
        target=torch.zeros(1,4,12);target[:,:,0]=torch.log1p(torch.tensor([[1.,2.,3.,4.]]));target[:,:,1]=torch.log1p(torch.tensor([[2.,3.,4.,5.]]))
        valid=torch.ones(1,4,dtype=torch.bool)
        scaled=target.clone();scaled[:,:,:2]=torch.log1p(torch.expm1(target[:,:,:2])*2)
        _,allocation,budget=structure_objectives(scaled,target,valid)
        self.assertLess(float(allocation),1e-5)
        self.assertGreater(float(budget),0)

if __name__=='__main__':unittest.main()
