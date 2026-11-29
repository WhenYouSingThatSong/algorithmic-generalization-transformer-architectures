"""Prepare source-backed DAG reproduction configs; never launches training."""
import copy
import json
from pathlib import Path
import yaml
import audit_sources

root=audit_sources.new
audit=audit_sources.result
out=root/'runs/strict_unlocking_preparation'
out.mkdir(parents=True,exist_ok=True)
(out/'source_audit.json').write_text(json.dumps(audit,indent=2,default=str))
hp=json.loads(json.dumps(audit['released_checkpoint']))
sources={'A':{k:copy.deepcopy(hp[k]) for k in ['model_config','train_config','data_config']}}
sources['B']={k:yaml.safe_load((audit_sources.original/'experiments/example_configs/our_method'/f'{k}.yaml').read_text())
              for k in ['model_config','train_config','data_config']}
for group,configs in sources.items():
    model,train,data=(configs[k] for k in ['model_config','train_config','data_config'])
    for k in ['vocab_sizes','factors','data_dim','label_dim','info_dim']: model.pop(k,None)
    for k in ['experiment_group','experiment_run_name','seed']: train.pop(k,None)
    # Only operational paths/logging change. Do not send to authors' W&B project.
    train['wandb_config']={'wandb_entity':None,'wandb_project':'unlocking-reproduction-local'}
    data['data_dir']='data/strict_unlocking_ADD'
    data['dag_config']['data_file_name']='train_data.pt'
    data['val_dag_config']['data_file_name']='val_data.pt'
    data['tokenizer_file_name']='tokenizer.pickle'
    dest=root/'experiments/configs'/f'strict_unlocking_{group}'
    dest.mkdir(parents=True,exist_ok=True)
    for key,value in configs.items():
        (dest/f'{key}.yaml').write_text(yaml.safe_dump(value,sort_keys=False))
manifest={
    'status':'PREPARED_NOT_TRAINING',
    'source_commit':audit['commit'],
    'training_seeds':[42,1234,2025],
    'A_evidence':'Released checkpoint hyperparameters, epoch=99, global_step=156300; paper B.5 architecture',
    'B_evidence':'Released example YAML; architecture independently confirmed in paper B.5; no B run checkpoint verified',
    'scope':'Original DAG modular ADD (mod23), not BFS. C is not a paper replication arm.',
    'budget':{'fixed_train_dataset_size':50000,'batch_size':32,'max_epochs':100,'batches_per_epoch':1563,'updates_at_100_epochs':156300},
    'unresolved':['B full run metadata unavailable in checked local release',
                  'Original generated dataset and its generation seed are not supplied in checked checkout',
                  'Requested training seeds differ from released A checkpoint seed 1584791061'],
    'operational_changes':['Separate data/output paths','Local offline W&B project (set WANDB_MODE=offline before launch)'],
    'launch_policy':'Do not launch before resolving original-task vs BFS scope and documenting evidence limits; no claim of bitwise reproduction.'}
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(manifest,indent=2))
