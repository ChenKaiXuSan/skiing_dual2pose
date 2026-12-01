import unittest
import numpy as np
import torch
from dual2pose.eval.evaluate_metapose import canonical_prediction_and_control, evaluate
from dual2pose.eval.metapose_inputs import sha256
from dual2pose.eval.pa_mpjpe import PAMetricAccumulator
from dual2pose.trainer.canonicalize import canonicalize_pose_torch


def _random_rotations(rng, shape):
    q, r = np.linalg.qr(rng.normal(size=(*shape, 3, 3)))
    q = q * np.sign(np.diagonal(r, axis1=-2, axis2=-1))[..., None, :]
    q[np.linalg.det(q) < 0, :, 0] *= -1  # proper rotations only
    return q.astype(np.float32)


class MetaPoseEvaluationTest(unittest.TestCase):
    def test_prediction_equal_to_left_input_scores_as_left_stream_in_both_gauges(self):
        # Random Unity poses put the eyes on either side, so the eye rule reverses about half
        # of the left bases; the own gauge must copy that handedness frame by frame.
        rng = np.random.default_rng(33)
        for ds,j in [('unity',15),('ski',13)]:
            left = rng.normal(size=(3,30,j,3)).astype(np.float32)
            right = rng.normal(size=(3,30,j,3)).astype(np.float32)
            kw = {} if ds == 'unity' else dict(left_hip=4,right_hip=5,neck=12,enforce_face_z_positive=False)
            lc, tl = canonicalize_pose_torch(torch.tensor(left),**kw, mode="per_frame")
            rc = canonicalize_pose_torch(torch.tensor(right),**kw, mode="per_frame")[0][:,:,-13:]
            if ds == 'unity':
                reversed_share = float((torch.linalg.det(tl['R']) < 0).float().mean())
                self.assertTrue(0.2 < reversed_share < 0.8)
            for gauge in ('own', 'input_left'):
                pred,avg = canonical_prediction_and_control(left[:,:,-13:],left,right,ds,gauge)
                torch.testing.assert_close(pred,lc[:,:,-13:],rtol=1e-5,atol=1e-5)
                torch.testing.assert_close(avg,(lc[:,:,-13:]+rc)/2,rtol=0,atol=0)

    def test_own_gauge_ignores_whole_body_rotation_that_input_left_gauge_counts(self):
        rng = np.random.default_rng(5)
        for ds,j in [('unity',15),('ski',13)]:
            left = rng.normal(size=(2,30,j,3)).astype(np.float32)
            rot = _random_rotations(rng, (2,30))
            shift = rng.normal(size=(2,30,1,3)).astype(np.float32)
            pelvis = left[:,:,-13:][:,:,4:6].mean(axis=2, keepdims=True)
            moved = (left[:,:,-13:]-pelvis) @ rot + pelvis + shift  # rigid motion about the pelvis
            reference = canonical_prediction_and_control(left[:,:,-13:],left,left,ds)[0]
            own = canonical_prediction_and_control(moved,left,left,ds)[0]
            archived = canonical_prediction_and_control(moved,left,left,ds,gauge='input_left')[0]
            torch.testing.assert_close(own,reference,rtol=1e-4,atol=1e-4)
            self.assertGreater(float((archived-reference).norm(dim=-1).mean()), 0.1)

    def test_own_gauge_scores_a_displaced_limb_joint(self):
        rng = np.random.default_rng(8)
        for ds,j in [('unity',15),('ski',13)]:
            left = rng.normal(size=(2,30,j,3)).astype(np.float32)
            pred = left[:,:,-13:].copy()
            pred[:,:,10] += np.array([.3, .4, 0], np.float32)  # right hand, not a basis landmark
            own, avg = canonical_prediction_and_control(pred,left,left,ds)
            error = (own-avg).norm(dim=-1)
            torch.testing.assert_close(error[:,:,10], torch.full((2,30),.5), rtol=1e-4, atol=1e-4)
            self.assertLess(float(error[:,:,[0,1,2,3,4,5,6,7,8,9,11,12]].max()), 1e-4)

    def test_unknown_gauge_is_rejected(self):
        left = np.random.default_rng(0).normal(size=(1,30,13,3)).astype(np.float32)
        with self.assertRaises(ValueError):
            canonical_prediction_and_control(left,left,left,'ski',gauge='target')

    def test_complete_saved_prediction_evaluation_keeps_partial_batch(self):
        import json
        import tempfile
        from pathlib import Path
        from contextlib import redirect_stdout
        import io
        rng = np.random.default_rng(9)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); cache=root/'cache'; run=root/'run'
            cache.mkdir(); run.mkdir()
            arrays={k:rng.normal(size=(5,30,13,3)).astype(np.float32) for k in ('left','right','target')}
            for name,a in arrays.items(): np.save(cache/f'{name}.npy',a)
            m=dict(dataset='ski',split='test',sample_count=5,time_window=30,representation='raw_pre_batch_canonicalization',
                   files={f'{k}.npy':sha256(cache/f'{k}.npy') for k in arrays})
            (cache/'manifest.json').write_text(json.dumps(m))
            pred_hashes={}
            for name in ('s1','metapose'):
                path=run/f'{name}_raw_left.npy'; np.save(path,arrays['left']); pred_hashes[path.name]=sha256(path)
            report=dict(status='complete_predictions_not_yet_scored',finite_coverage=1.,dataset='ski',windows=5,
                        native_test_cache=str(cache),native_test_manifest_sha256=sha256(cache/'manifest.json'),
                        predictions=pred_hashes)
            (run/'report.json').write_text(json.dumps(report))
            (run/'metrics.json').write_text('preserve archived metrics')
            control=PAMetricAccumulator()
            for sl in (slice(0,4),slice(4,5)):
                l,r,t=[canonicalize_pose_torch(torch.tensor(arrays[k][sl]),left_hip=4,right_hip=5,neck=12,enforce_face_z_positive=False, mode="per_frame")[0]
                       for k in ('left','right','target')]
                control.update((l+r)/2,t)
            control_path=root/'control.json'
            from dual2pose.eval.external_protocol import protocol_metadata
            control_path.write_text(json.dumps(dict(**protocol_metadata(),dataset='ski',
                cache_manifest_sha256=sha256(cache/'manifest.json'),average_control=control.result())))
            with redirect_stdout(io.StringIO()): result=evaluate(run,control_path)
            self.assertEqual(result['gauge'],'own')
            self.assertEqual(result['metapose']['sample_count'],5)
            self.assertEqual(result['metapose']['pa_frame_count'],150)
            self.assertEqual(result['metapose']['point_count'],1950)
            self.assertEqual(result['metapose']['acceleration_point_count'],1820)
            self.assertTrue(all(v==0 for v in result['current_average_control_delta'].values()))
            self.assertEqual((run/'metrics.json').read_text(), 'preserve archived metrics')
            self.assertTrue((run/'per_frame_common13_v1/metrics.json').is_file())
            with self.assertRaises(FileExistsError): evaluate(run,control_path)
            with redirect_stdout(io.StringIO()):
                fresh=evaluate(run,control_path,output_dir=root/'fresh',prediction_origin='fresh_training')
            self.assertFalse(fresh['native_predictions_reused'])
            self.assertEqual(fresh['prediction_origin'],'fresh_training')
            self.assertEqual(fresh['metapose'],result['metapose'])


if __name__ == '__main__':
    unittest.main()
