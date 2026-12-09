import unittest
import torch
from context_training_loss import (structure_objectives, configuration_objectives,
    audio_transition_loss,audio_counterfactual_loss,displaced_bar_audio,context_loss,
    cross_song_plan_diversity, articulation_distribution_loss)
from context_objective_version import (ARTICULATION_DISTRIBUTION_OBJECTIVE, OBJECTIVE_VERSION,
                                       LEGACY_OBJECTIVE_VERSION, TOUCH_ZONE_OBJECTIVE)
from chart_schema_v3 import VOCAB_SIZE
from v3_worker import accumulation_window_count


class QualityReductionTests(unittest.TestCase):
    def setUp(self):
        generator=torch.Generator().manual_seed(12)
        self.logits=torch.randn(3,4,VOCAB_SIZE,generator=generator,requires_grad=True)
        self.plan=torch.rand(3,9,12,generator=generator,requires_grad=True)
        self.expected=torch.rand(3,9,12,generator=generator)
        self.events=torch.tensor([[3,2,0,0],[4,5,2,0],[6,7,8,2]])
        self.bar_lengths=[4,6,9]

    def evaluate(self,start,end,weights=None,version=OBJECTIVE_VERSION):
        lengths=self.bar_lengths[start:end]
        width=max(lengths)
        plan=self.plan[start:end,:width]
        logits=self.logits[start:end]
        rhythm=torch.zeros(end-start,width,16)
        valid=torch.arange(width)[None,:]<torch.tensor(lengths)[:,None]
        return context_loss(dict(token=logits,plan=plan,rhythm=rhythm),self.events[start:end],
            self.expected[start:end,:width],rhythm,valid,quality_weights=weights,
            objective_version=version,bar_lengths=lengths)

    def test_single_window_weight_survives_and_old_snapshot_preserves_cancellation(self):
        baseline,_=self.evaluate(0,1)
        weighted,_=self.evaluate(0,1,torch.tensor([.5]))
        torch.testing.assert_close(weighted,.5*baseline)
        baseline_grad,=torch.autograd.grad(baseline,self.logits)
        weighted_grad,=torch.autograd.grad(weighted,self.logits)
        torch.testing.assert_close(weighted_grad,.5*baseline_grad)
        old,_=self.evaluate(0,1,version=ARTICULATION_DISTRIBUTION_OBJECTIVE)
        old_weighted,parts=self.evaluate(0,1,torch.tensor([.5]),ARTICULATION_DISTRIBUTION_OBJECTIVE)
        torch.testing.assert_close(old_weighted,old)
        self.assertIn('articulation_allocation',parts)

    def test_padding_units_and_short_last_microbatch_keep_loss_and_gradients(self):
        unweighted,parts=self.evaluate(0,3)
        all_one,all_one_parts=self.evaluate(0,3,torch.ones(3))
        torch.testing.assert_close(all_one,unweighted)
        self.assertEqual(all_one_parts,parts)

        weights=torch.tensor([.6,0.,1.4])
        together,_=self.evaluate(0,3,weights)
        first,_=self.evaluate(0,2,weights[:2])
        last,_=self.evaluate(2,3,weights[2:])
        first_group_count=accumulation_window_count(0,2,2,3)
        last_group_count=accumulation_window_count(1,2,2,3)
        split=first*(2/first_group_count)+last/last_group_count
        torch.testing.assert_close(together,split)
        together_grads=torch.autograd.grad(together,(self.logits,self.plan))
        split_grads=torch.autograd.grad(split,(self.logits,self.plan))
        for expected,actual in zip(together_grads,split_grads):
            torch.testing.assert_close(actual,expected)
            self.assertEqual(torch.count_nonzero(actual[1]),0)
        self.assertEqual(accumulation_window_count(3,2,2,7),3)

    def test_quality_bounds_are_validated_and_a_zero_weight_has_no_gradient(self):
        for weight in (-.1,4.1,float('nan'),float('inf')):
            with self.assertRaisesRegex(ValueError,'训练质量权重无效'):
                self.evaluate(0,1,torch.tensor([weight]))
        zero,_=self.evaluate(0,1,torch.zeros(1))
        grad,=torch.autograd.grad(zero,self.logits)
        self.assertEqual(zero.item(),0.)
        self.assertEqual(torch.count_nonzero(grad),0)

class StructureTests(unittest.TestCase):
    def test_chord_allocation_observes_location_and_quieter_chorus(self):
        target = torch.zeros(1, 8, 12)
        target[..., 0] = torch.log1p(torch.tensor(2.))
        target[..., 1] = torch.log1p(torch.tensor([[3.] * 4 + [2.] * 4]))
        roles = torch.tensor([[9] * 4 + [10] * 4])
        valid = torch.ones(1, 8, dtype=torch.bool)
        self.assertEqual(float(sum(articulation_distribution_loss(target, target, roles, valid))), 0)
        misplaced = target.flip(1).clone().requires_grad_()
        allocation, transition, contrast = articulation_distribution_loss(misplaced, target, roles, valid)
        self.assertGreater(float(allocation.detach()), 0)
        self.assertGreater(float(transition.detach()), 0)
        self.assertGreater(float(contrast.detach()), 0)
        (allocation + transition + contrast).backward()
        self.assertTrue(torch.isfinite(misplaced.grad).all())
        self.assertGreater(float(misplaced.grad.abs().sum()), 0)

    def test_missing_chords_receive_gradient_below_the_attack_rate(self):
        target = torch.zeros(1, 8, 12)
        target[..., :2] = torch.log1p(torch.tensor([2., 3.]))
        predicted = target.clone()
        predicted[..., 1] = torch.log1p(torch.tensor(1.))
        predicted.requires_grad_()
        loss = sum(articulation_distribution_loss(
            predicted, target, None, torch.ones(1, 8, dtype=torch.bool)))
        loss.backward()
        self.assertGreater(float(loss.detach()), 0)
        self.assertLess(float(predicted.grad[..., 1].sum()), 0)
        self.assertTrue(torch.isfinite(predicted.grad).all())

    def test_articulation_distribution_masks_padding_and_authored_silence(self):
        target = torch.zeros(2, 9, 12)
        target[0, :3, :2] = torch.log1p(torch.tensor([1., 2.]))
        valid = torch.zeros(2, 9, dtype=torch.bool)
        valid[:, :3] = True
        predicted = target.clone()
        predicted[:, 3:] = 5
        predicted.requires_grad_()
        loss = sum(articulation_distribution_loss(predicted, target, None, valid))
        loss.backward()
        self.assertEqual(float(loss.detach()), 0)
        self.assertTrue(torch.equal(predicted.grad[:, 3:], torch.zeros_like(predicted.grad[:, 3:])))
        empty = sum(articulation_distribution_loss(predicted, target, None, ~torch.ones_like(valid)))
        self.assertEqual(float(empty.detach()), 0)

    def test_articulation_loss_is_versioned_for_old_checkpoint_resumes(self):
        plan = torch.zeros(1, 8, 12)
        plan[..., :2] = torch.log1p(torch.tensor([2., 2.]))
        expected = plan.clone()
        expected[:, 4:, 1] = torch.log1p(torch.tensor(3.))
        predictions = dict(token=torch.zeros(1, 2, VOCAB_SIZE), plan=plan,
                           rhythm=torch.zeros(1, 8, 16), mert_plan=plan,
                           mert_rhythm=torch.zeros(1, 8, 16))
        args = dict(target=torch.ones(1, 2, dtype=torch.long), plan_target=expected,
                    rhythm_target=torch.zeros(1, 8, 16), plan_valid=torch.ones(1, 8, dtype=torch.bool),
                    section_roles=torch.tensor([[9] * 4 + [10] * 4]))
        old, old_parts = context_loss(predictions, **args, objective_version=TOUCH_ZONE_OBJECTIVE)
        new, new_parts = context_loss(predictions, **args, objective_version=OBJECTIVE_VERSION)
        self.assertNotIn('articulation_allocation', old_parts)
        self.assertGreater(new_parts['articulation_allocation'], 0)
        self.assertGreater(new_parts['mert_articulation_allocation'], 0)
        self.assertGreater(float(new), float(old))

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
