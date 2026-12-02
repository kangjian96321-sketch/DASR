"""Phase isolation, actual attack forwarding, CLI coverage and cache invalidation."""
import argparse
import copy
import io
import json
import runpy
import sys
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from dasr_aligned import common, joint, continual_baselines
from dasr_aligned.attack_config import (
    add_attack_arguments, apply_attack_arguments, attack_parameters,
    evaluation_protocol, for_test, validate_attack_config,
)
from dasr_aligned.baseline_losses import BaselineOptions
from run_attack_steps import training_entry, METHODS

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('sequence', ['forward', 'reverse'])
@pytest.mark.parametrize('dataset,backbone', [('cifar100','wrn'), ('imagenette','resnet18')])
def test_all_entrypoints_defaults_and_overrides(method, sequence, dataset, backbone, monkeypatch):
    entry = ROOT / training_entry(method, sequence)
    for custom in (False, True):
        args = ['--dataset',dataset,'--backbone',backbone,'--dry-run']
        if custom:
            args += ['--train-steps','7','--validation-steps','31','--test-steps','61',
                     '--val-patch-size','3','--test-pgd-linf-steps','101',
                     '--test-patch-alpha','.04','--enable-autoattack',
                     '--test-samples','800','--test-subset-seed','77']
        monkeypatch.setattr(sys, 'argv', [str(entry), *args])
        out = io.StringIO()
        with redirect_stdout(out):
            runpy.run_path(str(entry), run_name='__main__')
        result = json.JSONDecoder().raw_decode(out.getvalue().strip())[0]
        cfg = result.get('config', result)
        assert cfg['train_attack_steps'] == (7 if custom else 10)
        assert cfg['eval_attack_steps'] == cfg['cw_eval_steps'] == (31 if custom else 50)
        assert cfg['test_attack_steps'] == (61 if custom else 50)
        assert cfg['test_samples'] == (800 if custom else 1000)
        assert cfg['test_subset_seed'] == (77 if custom else 42)
        assert any(a.startswith('autoattack') for a in cfg['final_test_methods']) == custom
        if custom:
            assert cfg['validation_attack_overrides']['patch']['size'] == 3
            assert cfg['test_attack_overrides']['pgd']['steps'] == 101
            assert cfg['test_attack_overrides']['patch']['alpha'] == .04


@pytest.mark.parametrize('task,native', [('pgd','pgd'), ('pgd_l2','pgd_l2'), ('patch','patch'), ('cw_l2','cw_l2')])
def test_actual_native_attack_receives_phase_parameters(task, native, monkeypatch):
    cfg = common.ExperimentConfig('test')
    cfg.validation_attack_overrides = {
        'pgd': dict(steps=23, eps=.02, alpha=.003),
        'pgd_l2': dict(steps=24, eps=.9, alpha=.03),
        'patch': dict(steps=25, size=5, alpha=.07),
        'cw_l2': dict(steps=26, c=12., kappa=.5, lr=.02, bound_eps=.8),
    }
    cfg.test_attack_overrides = {
        'pgd': dict(steps=73, eps=.04, alpha=.006),
        'pgd_l2': dict(steps=74, eps=1.1, alpha=.06),
        'patch': dict(steps=75, size=6, alpha=.04),
        'cw_l2': dict(steps=76, c=14., kappa=1., lr=.04, bound_eps=1.2),
    }
    captured = []
    def fake(model, x, y, **kw):
        captured.append(kw)
        return x.detach()
    monkeypatch.setattr(common.NativeAdversary, native, fake)
    x,y = torch.rand(1,3,32,32), torch.zeros(1,dtype=torch.long)
    model = torch.nn.Identity()
    saved = copy.deepcopy(asdict(cfg))
    for phase, current in [('validation',cfg), ('test',for_test(cfg))]:
        common.generate_attack(model,x,y,task,current,training=False,rng_seed=42)
        expected = attack_parameters(cfg,task,phase)
        renamed = {'steps':'iters','size':'patch_size'}
        assert captured[-1] == {renamed.get(k,k):v for k,v in expected.items()}
    common.generate_attack(model,x,y,task,cfg,training=True,rng_seed=42)
    assert captured[-1]['iters'] == 10
    if task=='patch':
        assert captured[-1]['patch_size']==8 and captured[-1]['alpha']==.1
    if task=='cw_l2':
        assert captured[-1] == dict(c=1., kappa=0, iters=10, lr=.01)
    if task=='pgd':
        assert captured[-1]['eps']==8/255
    if task=='pgd_l2':
        assert captured[-1]['eps']==.5
    assert asdict(cfg) == saved


def test_defaults_are_10_50_50_and_aa_is_standard_opt_in():
    parser = argparse.ArgumentParser()
    add_attack_arguments(parser)
    cfg = common.ExperimentConfig('test')
    apply_attack_arguments(cfg,parser.parse_args([]))
    assert cfg.train_attack_steps == 10
    for phase in ['validation','test']:
        assert all(attack_parameters(cfg,t,phase)['steps']==50 for t in ['patch','pgd','pgd_l2','cw_l2'])
    assert not any(t.startswith('autoattack') for t in cfg.final_test_methods)
    apply_attack_arguments(cfg,parser.parse_args(['--enable-autoattack','--test-pgd-l2-eps','1.3']))
    assert cfg.final_test_methods[-2:]==('autoattack_l2','autoattack')
    assert attack_parameters(cfg,'autoattack_l2','test')==dict(version='standard',eps=1.3,norm='L2')


def test_test_seed_does_not_change_validation_config():
    parser=argparse.ArgumentParser();add_attack_arguments(parser)
    cfg=common.ExperimentConfig('test',evaluation_seed=42)
    apply_attack_arguments(cfg,parser.parse_args(['--test-seed','71']))
    assert cfg.evaluation_seed==42
    assert for_test(cfg).evaluation_seed==71


@pytest.mark.parametrize('flag,value', [('--validation-steps','0'),('--test-steps','-1'),
    ('--test-pgd-l2-eps','nan'),('--val-patch-size','33'),('--test-patch-alpha','-1'),
    ('--test-cw-lr','0'),('--val-cw-kappa','-1'),('--val-pgd-linf-steps','0')])
def test_invalid_parameters_rejected(flag,value):
    parser=argparse.ArgumentParser(); add_attack_arguments(parser)
    with pytest.raises(ValueError):
        apply_attack_arguments(common.ExperimentConfig('test'),parser.parse_args([flag,value]))


@pytest.mark.parametrize('method',['gsa','derpp','trades','mart','joint','dasr'])
def test_test_settings_excluded_from_training_identity_validation_included(method):
    cfg=common.ExperimentConfig(method)
    def spec(c):
        if method=='joint':return joint.training_spec(c,joint.JointOptions())
        if method=='dasr':
            import train_DASR
            return train_DASR.protocol_settings(c,True,1.,False)
        if method=='gsa':
            from dasr_aligned.source_replay import runner
            return runner.protocol_settings(c,runner.from_host_options(BaselineOptions('gsa')))
        return continual_baselines.protocol_settings(c,BaselineOptions(method))
    original=spec(cfg)
    cfg.test_attack_steps=100
    cfg.test_evaluation_seed=33
    cfg.test_attack_overrides={'patch':dict(size=7,alpha=.07)}
    assert spec(cfg)==original
    cfg.validation_attack_overrides={'patch':dict(size=6)}
    assert spec(cfg)!=original


@pytest.mark.parametrize('field,value',[('steps',83),('eps',.8),('alpha',.04)])
def test_final_fingerprint_tracks_each_pgd_parameter(tmp_path,field,value):
    from test_joint_training import TinyModel,bundle
    cfg=common.ExperimentConfig('test',run_directory=str(tmp_path))
    model,data=TinyModel().eval(),bundle()
    before=joint.evaluation_spec(model,data,for_test(cfg),'sig')
    cfg.test_attack_overrides={'pgd_l2':{field:value}}
    after=joint.evaluation_spec(model,data,for_test(cfg),'sig')
    assert before!=after


def test_cached_features_invalidate_patch_alpha_and_cw_c(tmp_path):
    from test_joint_training import TinyModel,bundle
    from dasr_aligned.feature_plots import make_feature_store
    model,data=TinyModel().eval(),bundle()
    cfg=common.ExperimentConfig('test',run_directory=str(tmp_path))
    first=make_feature_store(model,data.test,for_test(cfg))
    cfg.test_attack_overrides={'patch':dict(alpha=.07),'cw_l2':dict(c=15.)}
    second=make_feature_store(model,data.test,for_test(cfg))
    assert first.signature!=second.signature


def test_aa_constructor_remains_standard():
    # AA has its own heterogeneous iteration/query budgets; no global step override.
    import inspect
    source=inspect.getsource(common.evaluate_autoattack)
    assert 'version="standard"' in source
    assert '.n_iter =' not in source and '.n_queries =' not in source


def test_patch_alpha_changes_actual_attack_pixels():
    from test_source_replay import Tiny
    torch.set_num_threads(2)
    model=Tiny().eval()
    x=torch.rand(2,3,32,32);y=torch.tensor([0,1])
    cfg=common.ExperimentConfig('test',test_attack_steps=2)
    a=common.generate_attack(model,x,y,'patch',for_test(cfg),False,rng_seed=51)
    cfg.test_attack_overrides={'patch':dict(alpha=.003)}
    b=common.generate_attack(model,x,y,'patch',for_test(cfg),False,rng_seed=51)
    assert not torch.equal(a,b)
    assert torch.equal((a!=x).any(dim=1),(b!=x).any(dim=1))
