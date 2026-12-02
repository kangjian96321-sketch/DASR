import copy
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
import evaluate_attacks as ev
from dasr_aligned import common
from dasr_aligned.attack_config import attack_parameters
from dasr_aligned.checkpoint_evaluation import atomic_json, sha256_file, read_json, selected_checkpoint

class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(12, 10)
        self.register_buffer("saved_buffer", torch.tensor([1.25]))

    def forward(self, x):
        return self.linear(x.flatten(1))

def tree_hash(root):
    return {str(p.relative_to(root)): ev.sha256_file(p) for p in root.rglob("*") if p.is_file()}

def make_run(tmp_path, method, reverse=False):
    run = tmp_path / "native_run"
    run.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    sequence = ("clean", "pgd", "pgd_l2", "patch") if reverse else ("clean", "patch", "pgd_l2", "pgd")
    if method == "joint":
        sequence = ("clean", "joint")
    cfg = common.ExperimentConfig(method="dasr_dtr_fg_adaptive_lazy" if method == "dasr" else "joint_mean" if method == "joint" else method,
                                  dataset="cifar10", data_root=str(data), device="cpu", workers=0,
                                  batch_size=256, task_sequence=sequence, run_directory=str(run),
                                  depth=10, widen_factor=1, evaluation_seed=135,
                                  linf_alpha=0.027, l2_alpha=0.131)
    cfg.eval_attack_steps, cfg.cw_eval_steps = 20, 30
    raw = common.config_to_dict(cfg)
    # Legacy DASR-main (3) saves none of the newly added fields.
    for key in ("test_attack_steps", "test_attack_overrides", "validation_attack_overrides"):
        raw.pop(key, None)
    ev.atomic_json(run / "config.json", raw)
    model = Tiny()
    with torch.no_grad():
        model.linear.weight.zero_()
        model.linear.bias.zero_()
        model.linear.bias[0] = 1.0
    selected = copy.deepcopy(model.state_dict())
    stage, task = len(sequence) - 1, sequence[-1]
    payload = {"model": selected, "epoch": 11, "stage": stage, "task": task}
    signature = "original-training-signature"
    if method == "dasr":
        meta = {"identity": {"signature": signature}, "settings": {"config": raw}, "status": "experiment"}
        ev.atomic_json(run / "comparison_config.json", meta)
        payload.update(identity=meta["identity"], settings=meta["settings"], completed=True)
        best = run / f"stage{stage}_{task}_selected.pt"
    elif method in ("sseat", "crt"):
        payload.update(task_index=stage, extra={"method": "regularized_crt" if method == "crt" else method})
        best = run / f"stage_{stage:02d}_{task}_best.pt"
        torch.save({"stage": stage, "model": selected}, run / "completed_stage.pt")
    else:
        payload.update(signature=signature, phase=task)
        ev.atomic_json(run / ("joint_config.json" if method == "joint" else "baseline_config.json"), {"signature": signature, "config": raw})
        ev.atomic_json(run / "run_complete.json", {"training_signature": signature, "training_complete": True})
        best = run / ("joint_best.pt" if method == "joint" else f"stage{stage}_{task}_best.pt")
    torch.save(payload, best)
    with torch.no_grad():
        model.linear.bias[0] = -10
        model.linear.bias[1] = 10
    # Intentionally wrong last/progress weights: a bad selection will fail.
    torch.save({"model": model.state_dict(), "best_snapshot": payload}, run / "last.pt")
    torch.save({"model": model.state_dict()}, run / "progress.pt")
    ev.atomic_json(run / "final_test.json", {"pgd_l2": 61.4, "pgd": 40.2, "clean": 85.1})
    ev.atomic_json(run / "final_test_meta.json", {"evaluation_settings": {"eval_attack_steps": 20}})
    ev.atomic_json(run / "data_split.json", {"train_indices": [0, 1], "val_indices": [2], "test_size": 10000})
    args = ev.build_parser().parse_args(["--run-dir", str(run),
                                  "--output-dir", str(tmp_path / "new_test"), "--expect-method", method,
                                  "--progress-every", "10000"])
    return args, cfg, raw, run, best

@pytest.mark.parametrize("method", ev.METHODS)
@pytest.mark.parametrize("reverse", [False, True])
def test_completed_model_testing_all_methods_is_read_only(tmp_path, monkeypatch, method, reverse):
    args, cfg, raw, run, best = make_run(tmp_path, method, reverse)
    before = tree_hash(run)
    monkeypatch.setattr(common, "make_backbone", lambda cfg: Tiny())
    loader = DataLoader(TensorDataset(torch.zeros(10000,3,2,2),torch.arange(10000)%10),batch_size=256)
    monkeypatch.setattr(common, "build_dataloaders", lambda cfg: SimpleNamespace(test=loader,train_indices=[0,1],val_indices=[2]))
    seen=[]
    def checked(model, batches, attack, config, device):
        assert model(torch.zeros(2,3,2,2)).argmax(1).tolist()==[0,0]
        assert torch.equal(model.saved_buffer,torch.tensor([1.25]))
        assert config._attack_base.eval_attack_steps==20
        assert config.train_attack_steps==10
        assert config._attack_base.l2_alpha==.131
        assert config.batch_size==cfg.batch_size and config.evaluation_seed==135
        parameters=attack_parameters(config,attack,'test')
        assert parameters['steps']==(0 if attack=='clean' else 50)
        seen.append(attack)
        return 100.
    monkeypatch.setattr(common,'evaluate_accuracy',checked)
    assert ev.run(args)==0
    report=read_json(args.output_dir/'attack_results.json')
    assert report['complete'] and seen==['clean','patch','cw_l2','pgd_l2','pgd']
    assert report['protocol']['test_subset']['effective_samples']==1000
    assert len(read_json(args.output_dir/'test_subset.json')['indices'])==1000
    assert report['protocol']['selected_checkpoint']['path']==str(best)
    assert tree_hash(run)==before
    args.resume=True
    assert ev.run(args)==0
    assert len(seen)==5
    assert tree_hash(run)==before
    args.test_patch_alpha=.02
    with pytest.raises(ValueError,match='different'):
        ev.run(args)
    assert tree_hash(run)==before


def test_aa_is_optional_and_all_files_are_redirected(tmp_path,monkeypatch):
    args,cfg,raw,run,best=make_run(tmp_path,'dasr')
    before=tree_hash(run)
    args.enable_autoattack=True
    args.test_attacks=['autoattack_l2','autoattack']
    args.test_pgd_l2_eps=.8
    monkeypatch.setattr(common,'make_backbone',lambda cfg:Tiny())
    loader=DataLoader(TensorDataset(torch.zeros(10000,3,2,2),torch.arange(10000)%10),batch_size=256)
    monkeypatch.setattr(common,'build_dataloaders',lambda cfg:SimpleNamespace(test=loader,train_indices=[0,1],val_indices=[2]))
    calls=[]
    def aa(model,loader,norm,eps,cfg,device):
        calls.append((norm,eps))
        assert cfg.run_dir==args.output_dir
        atomic_json(cfg.run_dir/'autoattack_subset.json',{'test':True})
        (cfg.run_dir/f'autoattack_{norm}.log').write_text('test')
        return 80.
    monkeypatch.setattr(common,'evaluate_autoattack',aa)
    assert ev.run(args)==0
    assert calls==[('L2',.8),('Linf',8/255)]
    assert tree_hash(run)==before


def test_tuple_json_metadata_is_accepted_but_real_mismatch_rejected(tmp_path):
    args,cfg,raw,run,best=make_run(tmp_path,'dasr')
    payload=torch.load(best,weights_only=False,map_location='cpu')
    payload['settings']['config']['task_sequence']=tuple(raw['task_sequence'])
    torch.save(payload,best)
    selected_checkpoint(run,raw,'dasr')
    meta=read_json(run/'comparison_config.json')
    meta['settings']['config']['l2_alpha']=.999
    atomic_json(run/'comparison_config.json',meta)
    with pytest.raises(ValueError,match='l2_alpha'):
        selected_checkpoint(run,raw,'dasr')


@pytest.mark.parametrize('problem',['missing_best','incomplete','wrong_stage','changed_config'])
def test_reject_inconsistent_best(tmp_path,problem):
    args,cfg,raw,run,best=make_run(tmp_path,'gsa')
    if problem=='missing_best':best.unlink()
    elif problem=='incomplete':atomic_json(run/'run_complete.json',{'training_complete':False})
    elif problem=='wrong_stage':
        value=torch.load(best,weights_only=False,map_location='cpu');value['stage']=-1;torch.save(value,best)
    else:raw['l2_alpha']=.9
    with pytest.raises((ValueError,FileNotFoundError)):
        selected_checkpoint(run,raw,'gsa')
