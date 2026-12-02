"""Sample identity across every attack, native final paths, features and resume."""
from collections import Counter
from dataclasses import asdict
import copy
import json
import random
import sys
import types

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from dasr_aligned import common, joint, feature_plots
from dasr_aligned.attack_config import for_test
from dasr_aligned.test_subset import (
    POLICY, make_shared_test_loader, prepare_test_loaders, save_test_subset,
    subset_manifest, original_test_ids,
)


@pytest.fixture(autouse=True)
def small_cpu_threads():
    previous=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def dataset(n=3000, classes=10):
    x=torch.arange(n,dtype=torch.float32).view(n,1,1,1).expand(n,3,2,2).clone()/n
    return TensorDataset(x,torch.arange(n)%classes)


def config(tmp_path, **kwargs):
    return common.ExperimentConfig('dasr',dataset='cifar10',run_directory=str(tmp_path),
                                  batch_size=128,workers=0,device='cpu',**kwargs)


@pytest.mark.parametrize('name,classes',[('cifar10',10),('cifar100',100),('imagenette',10)])
def test_balanced_1000_is_method_and_training_seed_independent(tmp_path,name,classes):
    loader=DataLoader(dataset(classes=classes),batch_size=128)
    cfg=config(tmp_path);cfg.dataset=name
    py_state,torch_state=random.getstate(),torch.get_rng_state().clone()
    baseline=None
    for method in ['dasr','sseat','crt','trades','mart','derpp','gsa','joint_mean']:
        cfg.method=method;cfg.seed+=1;cfg.evaluation_seed+=13
        selected=make_shared_test_loader(loader,cfg)
        record=subset_manifest(selected)
        assert len(record['indices'])==len(set(record['indices']))==1000
        assert Counter(selected.dataset.targets)==dict.fromkeys(range(classes),1000//classes)
        if baseline is None:baseline=record['indices']
        assert record['indices']==baseline
    assert random.getstate()==py_state and torch.equal(torch.get_rng_state(),torch_state)
    cfg.test_subset_seed+=1
    assert make_shared_test_loader(loader,cfg).dataset.indices!=baseline


@pytest.mark.parametrize('requested',[0,3000,4000])
def test_full_test_set_uses_same_natural_order_for_aa(tmp_path,requested):
    loader=DataLoader(dataset(),batch_size=128)
    cfg=config(tmp_path,test_samples=requested,autoattack_samples=17)
    shared=make_shared_test_loader(loader,cfg)
    assert shared.dataset.indices==list(range(3000))
    assert common.autoattack_subset_indices(shared.dataset,cfg)==list(range(3000))


@pytest.mark.parametrize('workers',[0,1])
def test_loader_workers_keep_exact_selected_order(tmp_path,workers):
    cfg=config(tmp_path,test_samples=100)
    loader=DataLoader(dataset(300),batch_size=17,num_workers=workers,persistent_workers=bool(workers))
    selected=make_shared_test_loader(loader,cfg)
    actual=torch.cat([x[:,0,0,0] for x,_ in selected])
    assert torch.equal(actual,loader.dataset.tensors[0][selected.dataset.indices,0,0,0])


def test_validation_and_training_objects_and_selection_are_untouched(tmp_path,monkeypatch):
    train=DataLoader(dataset(200),batch_size=32)
    val=DataLoader(dataset(300),batch_size=32)
    test=DataLoader(dataset(3000),batch_size=128)
    bundle=common.DataBundle(train,train,val,val,test,[1,2],[3,4])
    cfg=config(tmp_path,test_samples=100)
    before=asdict(cfg)
    selected=prepare_test_loaders(bundle,cfg)
    assert selected.train is train and selected.val is val and selected.selection_val is val
    assert bundle.test is test and len(bundle.test.dataset)==3000
    assert len(selected.test.dataset)==100
    assert asdict(cfg)==before
    counts=[]
    monkeypatch.setattr(common,'evaluate_accuracy',lambda m,l,t,c,d:counts.append(len(l.dataset)) or 10.)
    common.evaluate_for_selection(None,bundle,'patch',['clean','patch'],cfg,torch.device('cpu'))
    assert counts==[300,300]


@pytest.mark.parametrize('path',['common','joint'])
@pytest.mark.parametrize('features',[False,True])
def test_all_seven_conditions_receive_identical_images_and_feature_ids(tmp_path,monkeypatch,path,features):
    from test_final_feature_plots import TinyFeatureModel
    cfg=config(tmp_path,final_test_methods=('clean','patch','cw_l2','pgd_l2','pgd','autoattack_l2','autoattack'),
               plot_final_features=features,autoattack_samples=1,autoattack_batch_size=47)
    loader=DataLoader(dataset(),batch_size=128)
    bundle=common.DataBundle(loader,loader,loader,loader,loader,[],[])
    seen={}
    def attack(model,x,y,task,cfg,training):
        assert not training
        seen.setdefault(task,[]).extend((x[:,0,0,0]*3000).round().long().tolist())
        return x
    class AA:
        def __init__(self,model,**kwargs):
            assert kwargs['version']=='standard'
            self.attack='autoattack_l2' if kwargs['norm']=='L2' else 'autoattack'
        def run_standard_evaluation(self,x,y,bs):
            assert len(x)==len(y)==1000 and bs==47
            seen[self.attack]=(x[:,0,0,0]*3000).round().long().tolist()
            return x
    monkeypatch.setattr(common,'generate_attack',attack)
    monkeypatch.setitem(sys.modules,'autoattack',types.SimpleNamespace(AutoAttack=AA))
    monkeypatch.setattr(feature_plots.FeatureStore,'render',lambda *a:None)
    model=TinyFeatureModel().eval()
    if path=='common':common.final_evaluation(model,bundle,cfg,torch.device('cpu'))
    else:joint.final_test(model,bundle,cfg,torch.device('cpu'),'sig')
    record=json.loads((tmp_path/'test_subset.json').read_text())
    assert set(seen)==set(cfg.final_test_methods)
    assert all(ids==record['indices'] for ids in seen.values())
    aa_record=json.loads((tmp_path/'autoattack_subset.json').read_text())
    assert aa_record['indices']==record['indices']
    assert aa_record['subset_sha256']==record['subset_sha256']
    if features:
        _,values=feature_plots.load_feature_cache(tmp_path)
        for condition,item in values.items():
            assert item['ids'].tolist()==sorted(record['indices'])
            assert len(item['features'])==1000


def test_manifest_can_be_reused_and_rejects_wrong_data_or_tampering(tmp_path):
    cfg=config(tmp_path,test_samples=100)
    loader=DataLoader(dataset(),batch_size=128)
    first=make_shared_test_loader(loader,cfg);save_test_subset(first,tmp_path)
    cfg.test_subset_file=str(tmp_path/'test_subset.json')
    cfg.seed=99;cfg.test_subset_seed=200
    other=make_shared_test_loader(loader,cfg)
    assert other.dataset.indices==first.dataset.indices
    bad=dataset();bad.tensors[1][0]=9
    with pytest.raises(ValueError,match='different dataset'):
        make_shared_test_loader(DataLoader(bad,batch_size=128),cfg)
    cfg.test_samples=101
    with pytest.raises(ValueError,match='size/indices'):
        make_shared_test_loader(loader,cfg)
    cfg.test_samples=100
    record=json.loads((tmp_path/'test_subset.json').read_text())
    record['indices'][0]=record['indices'][1]
    (tmp_path/'test_subset.json').write_text(json.dumps(record))
    with pytest.raises(ValueError,match='size/indices'):
        make_shared_test_loader(loader,cfg)


def test_subset_change_invalidates_accuracy_and_feature_caches(tmp_path,monkeypatch):
    from test_final_feature_plots import TinyFeatureModel
    loader=DataLoader(dataset(),batch_size=128)
    bundle=common.DataBundle(loader,loader,loader,loader,loader,[],[])
    cfg=config(tmp_path,test_samples=100,final_test_methods=('clean','pgd'))
    model=TinyFeatureModel().eval();calls=[]
    monkeypatch.setattr(joint,'evaluate_accuracy',lambda m,l,a,c,d,**k:calls.append(a) or 20.)
    joint.final_test(model,bundle,cfg,torch.device('cpu'),'sig')
    first=json.loads((tmp_path/'final_test_meta.json').read_text())['fingerprint']
    old=feature_plots.make_feature_store(model,make_shared_test_loader(loader,cfg),for_test(cfg)).signature
    joint.final_test(model,bundle,cfg,torch.device('cpu'),'sig')
    assert calls==['clean','pgd']
    cfg.test_subset_seed=100
    joint.final_test(model,bundle,cfg,torch.device('cpu'),'sig')
    assert calls==['clean','pgd','clean','pgd']
    assert json.loads((tmp_path/'final_test_meta.json').read_text())['fingerprint']!=first
    new=feature_plots.make_feature_store(model,make_shared_test_loader(loader,cfg),for_test(cfg)).signature
    assert old!=new


def test_test_options_do_not_change_training_identity(tmp_path):
    import train_DASR
    from dasr_aligned import continual_baselines as baselines
    from dasr_aligned.baseline_losses import BaselineOptions
    cfg=config(tmp_path)
    specifications=[lambda c:train_DASR.protocol_settings(c,True,1.,False),
                    lambda c:joint.training_spec(c,joint.JointOptions()),
                    lambda c:baselines.protocol_settings(c,BaselineOptions('derpp'))]
    for spec in specifications:
        first=spec(cfg)
        changed=copy.copy(cfg);changed.test_samples=333;changed.test_subset_seed=123
        changed.test_subset_file='a_saved_test_subset.json'
        assert first==spec(changed)


def test_diagnostic_limit_is_shared_with_aa(tmp_path):
    cfg=config(tmp_path,max_eval_batches=2)
    loader=DataLoader(dataset(),batch_size=32)
    shared=make_shared_test_loader(loader,cfg)
    assert len(shared.dataset)==64
    assert subset_manifest(shared)['diagnostic_max_eval_batches']==2
    assert len(common.autoattack_subset_indices(shared.dataset,cfg))==64


def test_shortage_fails_without_duplicates(tmp_path):
    from test_autoattack_balanced import LabelsOnly
    cfg=config(tmp_path,test_samples=100)
    with pytest.raises(ValueError,match='Class 0'):
        make_shared_test_loader(DataLoader(LabelsOnly([1]+[20]*9),batch_size=32),cfg)


def test_dasr_changes_final_subset_without_retraining(tmp_path,monkeypatch):
    import train_DASR as dasr
    from ablation_config import method_name
    cfg=common.ExperimentConfig(method=method_name('uniform','full'),dataset='cifar10',
        device='cpu',workers=0,output_root=str(tmp_path),run_name='subset_resume',
        depth=10,widen_factor=1,batch_size=4,train_attack_steps=1,eval_attack_steps=1,
        test_attack_steps=1,task_epochs=dict.fromkeys(common.TASKS,1),
        max_train_batches=1,max_eval_batches=1,final_test_methods=('clean',),test_samples=4)
    dasr.run_experiment(cfg,policy='uniform',smoke=True)
    first=json.loads((cfg.run_dir/'final_test_meta.json').read_text())['fingerprint']
    # The inherited native eval-only path reserializes selected boundary metadata.
    # Its selected weights, epoch, score, validation and identity must stay fixed.
    # The independent evaluator separately tests that source files are untouched.
    checkpoints={p.name:torch.load(p,map_location='cpu',weights_only=False)
                 for p in cfg.run_dir.glob('*_selected.pt')}
    assert len(checkpoints)==len(common.TASKS)
    assert len(json.loads((cfg.run_dir/'test_subset.json').read_text())['indices'])==4
    monkeypatch.setattr(dasr,'train_epoch',lambda *a,**k:pytest.fail('Unexpected retraining'))
    cfg.resume=True;cfg.test_samples=2;cfg.test_subset_seed=71
    dasr.run_experiment(cfg,policy='uniform',smoke=True,eval_only=True)
    assert len(json.loads((cfg.run_dir/'test_subset.json').read_text())['indices'])==2
    assert json.loads((cfg.run_dir/'final_test_meta.json').read_text())['fingerprint']!=first
    for filename,before in checkpoints.items():
        after=torch.load(cfg.run_dir/filename,map_location='cpu',weights_only=False)
        assert before['model'].keys()==after['model'].keys()
        for key,value in before['model'].items():
            assert torch.equal(value,after['model'][key]),key
        for key in ('epoch','score','full_validation','identity'):
            assert before[key]==after[key],key
