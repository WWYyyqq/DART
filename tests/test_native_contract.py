"""Regression checks for algorithm fidelity and isolation of the default path."""
import copy
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from dart import __version__
from dart.common import (DEFAULT_CONFIG, HISTORICAL_CONFIG, ROOT, TUNED_BASELINE_CONFIG,
                         UNIFIED_BASELINE_CONFIG, check_recipe, matches_fingerprint, read_config, verify_sources)


class NativeContractTests(unittest.TestCase):
    def test_all_frozen_recipes_and_source_hashes(self):
        config = read_config(DEFAULT_CONFIG)
        verify_sources(config)
        historical = read_config(HISTORICAL_CONFIG)
        for name in ('SN', 'TT', 'D1'):
            with self.subTest(dataset=name):
                check_recipe(config, name)
                check_recipe(historical, name)
                recipe = config['datasets'][name]
                self.assertEqual(recipe['detector']['parameters']['selection_normal_source'], 'training')
                self.assertFalse(recipe['localizer']['parameters']['enable_modality_gate'])
        self.assertEqual(config['datasets']['TT'], historical['datasets']['TT'])
        self.assertEqual(config['datasets']['SN']['detector']['parameters']['threshold_percentile'], 95)
        self.assertEqual(config['datasets']['SN']['localizer']['neural_base_weight'], 0.35)
        self.assertEqual(config['datasets']['D1']['detector']['parameters']['anomaly_ratio'], 0.605)
        self.assertTrue(config['datasets']['D1']['detector']['parameters']['use_metric_local_score'])
        self.assertTrue(config['datasets']['D1']['detector']['parameters']['use_discriminative_head'])
        self.assertEqual(config['datasets']['D1']['detector']['threshold_normal_source'], 'validation')
        self.assertEqual(config['datasets']['D1']['detector']['parameters']['threshold_percentile'], 82.5)
        detector = config['datasets']['D1']['detector']
        baseline = read_config(TUNED_BASELINE_CONFIG)['datasets']['D1']['detector']
        self.assertEqual(detector['data'], baseline['data'])
        self.assertNotEqual(detector['cabl_data'], detector['data'])
        self.assertEqual(config['datasets']['D1']['localizer']['calibration']['n_estimators'], 500)
        self.assertEqual(historical['datasets']['D1']['detector']['parameters']['selection_normal_source'],
                         'validation')
        self.assertTrue(historical['datasets']['D1']['localizer']['parameters']['enable_modality_gate'])

    def test_reject_pointwise_margin_and_missing_reacr_loss(self):
        for section, key, value in [('detector', 'contrastive_mode', 'sample_joint'),
                                    ('detector', 'metric_kernel_sizes', [1, 1]),
                                    ('localizer', 'event_chain_loss_weight', 0),
                                    ('localizer', 'normal_pretrain_epochs', 0)]:
            config = copy.deepcopy(read_config(DEFAULT_CONFIG))
            config['datasets']['SN'][section]['parameters'][key] = value
            with self.assertRaises(ValueError):
                check_recipe(config, 'SN')

    def test_default_entry_plans_only_native_workers_and_preserves_alias(self):
        with tempfile.TemporaryDirectory() as output:
            subprocess.run([str(ROOT / 'run.sh'), 'plan', '--dataset', 'D3', '--output', output],
                           check=True, cwd=ROOT, capture_output=True, text=True)
            plan = json.loads((Path(output) / 'plan.json').read_text())
            self.assertEqual(plan['model']['version'], __version__)
            self.assertEqual(len(plan['jobs']), 2)
            self.assertEqual({j['dataset'] for j in plan['jobs']}, {'D1'})
            self.assertTrue(all('dart.worker' in j['command'] for j in plan['jobs']))
            self.assertFalse(plan['data_copied'])
            detector, localizer = plan['jobs']
            self.assertEqual(detector['backend'], 'cabl')
            self.assertEqual(detector['device'], 'cpu')
            self.assertEqual(localizer['backend'], 'reacr')

    def test_all_datasets_use_cabl_by_default_and_amplitude_remains_opt_in(self):
        with tempfile.TemporaryDirectory() as output:
            cmd = [str(ROOT / 'run.sh'), 'plan', '--dataset', 'SN', 'TT', 'D1',
                   '--device', 'cuda:0', '--epochs', '1', '--output', output]
            subprocess.run(cmd, check=True, cwd=ROOT, capture_output=True, text=True)
            plan_path = Path(output) / 'plan.json'
            plan = json.loads(plan_path.read_text())
            self.assertEqual(read_config(plan['config']), read_config(DEFAULT_CONFIG))
            for detector, localizer in zip(plan['jobs'][::2], plan['jobs'][1::2]):
                self.assertEqual((detector['backend'], detector['device']), ('cabl', 'cuda:0'))
                self.assertIn('--epochs', detector['command'])
                self.assertEqual((localizer['backend'], localizer['device']), ('reacr', 'cuda:0'))
            subprocess.run(cmd + ['--d1-detector', 'amplitude', '--config', str(HISTORICAL_CONFIG)],
                           check=True, cwd=ROOT, capture_output=True, text=True)
            plan = json.loads(plan_path.read_text())
            self.assertEqual(plan['config'], str(HISTORICAL_CONFIG))
            d1_detector = plan['jobs'][4]
            self.assertEqual((d1_detector['backend'], d1_detector['device']), ('amplitude', 'cpu'))
            self.assertNotIn('--epochs', d1_detector['command'])

    def test_audited_checkpoint_locks_require_original_recipe(self):
        versions = (
            '2ab5c233b24b46e877890e30482a3e8413ee7f6076848af689712ceed2d84f72',
            '323c75005ddbae16dfa45e8477a3093008476ffe582ed54b2de05366ad0b4361',
            'cc1346daa5e5833ce320d95390ed35bd4c6ac2d65db110d22e7b2f87df32cdc7',
        )
        config = read_config(HISTORICAL_CONFIG)
        altered = copy.deepcopy(config)
        altered['datasets']['D1']['detector']['parameters']['split_seed'] += 1
        for saved in versions:
            with self.subTest(saved=saved):
                self.assertTrue(matches_fingerprint(config, saved))
                self.assertFalse(matches_fingerprint(altered, saved))
                self.assertFalse(matches_fingerprint(read_config(DEFAULT_CONFIG), saved))

    def test_untuned_unified_checkpoint_requires_its_original_recipe(self):
        saved = '74b9f5dbe8d7ec3a919e34d71d5206cdb3329353daae84fd7b7ef1d6712e848d'
        self.assertTrue(matches_fingerprint(read_config(UNIFIED_BASELINE_CONFIG), saved))
        self.assertFalse(matches_fingerprint(read_config(DEFAULT_CONFIG), saved))

    def test_mean_cabl_numerics_and_unmodified_convolutions(self):
        code = r'''
import torch
from dart.common import read_config
from dart.detector import native, arguments, build_model
c=read_config(); s=native(c); r=c['datasets']['SN']['detector']
a=arguments(s,r,'cpu'); metadata=s.read_json(r['data']+'/metadata.json')
m=build_model(s,a,metadata,'cpu')
assert type(m) is s.TemporalSVDDModel
assert m.contrastive_mode == 'mean'
kernels=[v.kernel_size for v in m.graph_model.modules() if isinstance(v,torch.nn.Conv1d)]
assert kernels and all(k==(3,) for k in kernels), kernels
x=torch.zeros(3,m.svdd_dim,requires_grad=True)
with torch.no_grad():
    x[0,0]=4.; x[2,0]=10.
m.set_center(torch.zeros(m.svdd_dim))
labels=torch.tensor([0,1,1])
loss,detail=m.loss_function(x,labels,use_contrastive=True,contrastive_weight=.5,margin=1.)
assert detail['svdd']==16.
assert detail['contrastive']==0., detail  # pointwise hinge would be 8.5
loss.backward()
assert torch.isfinite(x.grad).all()
print('mean CABL and 3x1 native kernels verified')
'''
        self._isolated('tgsphere_python', code)

    def test_reacr_native_builder_and_sec_fusion_are_numerically_identical(self):
        code = r'''
import torch,dgl
from dart.common import read_config
from dart.localizer import native,arguments,data_config,rank_batch
c=read_config(); s=native(c); r=c['datasets']['SN']['localizer']
a=arguments(r,'cpu'); cfg=data_config(r,c['paths']['reacr_source'])
from models.reacr_rca_statistical_calibrator import StatisticalEvidenceCalibrator,predict_calibrated_scores
from models.reacr_rca_trainer import DyCauRCAModel
from models.reacr_rca_dsbg_dataset import DSBGWindow,create_dsbg_dataloader
torch.set_num_threads(1); torch.manual_seed(1)
m=s.build_model(a,45,12,config=cfg).eval()
assert type(m) is DyCauRCAModel
assert m.modality_gate is None
assert m.observation_prior is not None
windows=[]
for j in range(2):
    graphs=[]
    for t in range(12):
        g=dgl.graph((list(range(12)),[(i+1)%12 for i in range(12)]),num_nodes=12)
        g.edata['weight']=torch.ones(12)
        g.edata['edge_attr']=torch.zeros(12,5)
        graphs.append(g)
    label=torch.zeros(12); label[j]=1
    windows.append(DSBGWindow(graphs=graphs,features=torch.randn(12,12,45),
                   timestamps=list(range(12)),label=label,case_id=j,case_timestamp=j))
loader=create_dsbg_dataloader(windows,2,with_labels=True)
sec=StatisticalEvidenceCalibrator(**r['calibration']).fit_loader(loader)
batch=next(iter(loader))
adapter=rank_batch(m,sec,batch,'cpu',r['neural_base_weight'])
original=predict_calibrated_scores(m,sec,loader,torch.device('cpu'),r['neural_base_weight'])['scores']
torch.testing.assert_close(adapter,original,atol=0,rtol=0)
print('native builder, observation prior and SEC inference verified')
'''
        self._isolated('reacr_python', code)

    def _isolated(self, python, code):
        result = subprocess.run([read_config()['paths'][python], '-c', code], cwd=ROOT,
                                text=True, capture_output=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
