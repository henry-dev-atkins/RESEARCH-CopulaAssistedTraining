"""Configuration and data identity tests that do not require tensor libraries."""
import json
from pathlib import Path
import tempfile
import unittest
from dataclasses import asdict, replace
from scripts.train import TrainConfig, validate_config, parse_config, lr_multiplier, resolve_dtype, validate_resume, truncate_metrics
from nanochat.provenance import source_fingerprint


class ConfigTests(unittest.TestCase):
    def test_all_shipped_presets(self):
        root = Path(__file__).resolve().parents[1]
        for path in (root / 'configs').glob('*.json'):
            config = parse_config(['--config', str(path)])
            validate_config(config)
            self.assertGreater(config.batch_size * config.accumulation_steps, 0)

    def test_cli_false_override(self):
        c = parse_config(['--no-activation-checkpointing', '--active-fraction', '1', '--method', 'cat'])
        self.assertFalse(c.activation_checkpointing)
        self.assertEqual(c.active_fraction, 1)

    def test_bad_geometry_and_rank(self):
        for changes in ({'n_head': 5}, {'rank': 0}, {'active_fraction': 1.1},
                        {'seed': -1}, {'steps': 0}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_config(TrainConfig(**changes))

    def test_schedule_ends_at_minimum(self):
        c = TrainConfig(steps=100, lr_warmup_fraction=.1)
        self.assertAlmostEqual(lr_multiplier(0,c), .1)
        self.assertAlmostEqual(lr_multiplier(9,c), 1)
        self.assertAlmostEqual(lr_multiplier(99,c), c.min_lr_fraction)

    def test_compile_requires_dense(self):
        with self.assertRaises(ValueError):
            validate_config(TrainConfig(compile=True, method='cat'))
        validate_config(TrainConfig(compile=True, method='dense'))

    def test_layer_closure_cat_does_not_require_estimator_warmup(self):
        validate_config(TrainConfig(method='cat', active_fraction=.1,
                                    cat_closure='layer', warmup_steps=0,
                                    refresh_interval=0))

    def test_json_types_and_nonfinite_parameters_fail_early(self):
        invalid = [{'steps': True}, {'steps': 2.5}, {'compile': 'false'}, {'seed': 3.0},
                   {'weight_decay': float('nan')}, {'weight_decay': float('inf')},
                   {'cat_beta': 1.0}, {'beta1': -0.1}, {'muon_beta2': 2.0},
                   {'cat_ridge': -1}, {'variance_floor': 1e-50}, {'variance_floor': 1e300},
                   {'max_amp_retries': -1}, {'window_pattern': 'XL'}, {'sequence_len': '32'}]
        for change in invalid:
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_config(TrainConfig(**change))

    def test_large_seed_is_valid_and_reproducible_for_numpy(self):
        import numpy as np
        seed = 2**40 + 13
        validate_config(TrainConfig(seed=seed))
        np.random.seed(seed % 2**32)
        first = np.random.randint(0, 2**30)
        np.random.seed(seed % 2**32)
        self.assertEqual(first, np.random.randint(0, 2**30))

    def test_dtype_resolution(self):
        self.assertEqual(resolve_dtype('cpu', 'auto'), 'float32')
        self.assertEqual(resolve_dtype('cuda', 'auto', True), 'bfloat16')
        self.assertEqual(resolve_dtype('cuda', 'auto', False), 'float16')
        with self.assertRaises(ValueError): resolve_dtype('cpu', 'float16')
        with self.assertRaises(ValueError): resolve_dtype('cuda', 'bfloat16', False)

    def test_resume_rejects_source_precision_and_budget_mismatches(self):
        c = TrainConfig(steps=5, device='cpu', dtype='auto')
        execution = {'device_type':'cpu', 'compute_dtype':'float32'}
        state = {'format_version':2, 'config':asdict(c), 'model_config':{'layers':6},
                 'data_fingerprint':'data', 'source_fingerprint':'source', 'execution':execution,
                 'scaler':{}, 'step':2, 'tokens':2*c.batch_size*c.sequence_len*c.accumulation_steps,
                 'training_seconds':1., 'elapsed_seconds':2., 'best_val':4.}
        validate_resume(state,c,{'layers':6},'data','source',execution)
        # Relocating identical data is safe; the contents fingerprint governs identity.
        validate_resume(state,replace(c,data='/relocated/data'),{'layers':6},'data','source',execution)
        for edits in ({'source_fingerprint':'changed'}, {'tokens':1}, {'step':6},
                      {'training_seconds':float('nan')}, {'scaler':{'scale':65536}},
                      {'execution':{'device_type':'cuda','compute_dtype':'float16'}}):
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                validate_resume({**state,**edits},c,{'layers':6},'data','source',execution)
        with self.assertRaises(ValueError):
            validate_resume(state,replace(c,device='cuda'),{'layers':6},'data','source',execution)

    def test_legacy_resume_defaults_and_scaler_mismatch(self):
        c = TrainConfig(steps=2, device='cpu', dtype='float32')
        config = asdict(c); config.pop('max_amp_retries')
        state = {'format_version':1,'config':config,'model_config':{},'data_fingerprint':'data',
                 'scaler':{},'step':0,'tokens':0,'training_seconds':0.,'elapsed_seconds':1.,'best_val':5.}
        validate_resume(state,c,{},'data','source',{'device_type':'cpu','compute_dtype':'float32'})

    def test_log_recovery_handles_duplicates_truncation_and_torn_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'metrics.jsonl'
            p.write_text('\n'.join(['{"step":0,"val_loss":5}', '{"step":0,"val_loss":4}',
                                     '{"step":2}', '{"step":3}', '[1]', '{"step":']))
            self.assertTrue(truncate_metrics(p,2))
            rows=[json.loads(line) for line in p.read_text().splitlines()]
            self.assertEqual([r['step'] for r in rows],[0,2])
            self.assertEqual(rows[0]['val_loss'],4)
            self.assertTrue(truncate_metrics(p,0))
            self.assertEqual(len(p.read_text().splitlines()),1)

    def test_source_identity_tracks_code_not_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'nanochat').mkdir(); (root/'scripts').mkdir()
            source=root/'nanochat/model.py'; source.write_text('x = 1\n')
            first=source_fingerprint(root)
            (root/'outputs').mkdir(); (root/'outputs/result.json').write_text('{}')
            self.assertEqual(source_fingerprint(root),first)
            source.write_text('x = 2\n')
            self.assertNotEqual(source_fingerprint(root),first)


if __name__ == '__main__':
    unittest.main()
