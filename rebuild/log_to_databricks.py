"""Upload finished training runs to Databricks MLflow: parameters, per-epoch metrics, per-class metrics, and the best checkpoint.
Reads the same mlflow_config.yaml format as the earlier training code (databricks: host, token, experiment). The token is never printed.
Re-runnable: a run folder that was already uploaded (marker file .mlflow_logged) is skipped unless --force is given."""
import os, sys, json, glob, yaml, mlflow
CFG = next((p for p in ['/work/mlflow_config.yaml', '/workspace/mlflow_config.yaml', '/root/mlflow_config.yaml', '/mlflow_config.yaml'] if os.path.exists(p)), None)
assert CFG, 'mlflow_config.yaml not found in /work, /workspace, /root or /'
c = yaml.safe_load(open(CFG))['databricks']
os.environ['DATABRICKS_HOST'] = c['host']; os.environ['DATABRICKS_TOKEN'] = c['token']
mlflow.set_tracking_uri('databricks'); mlflow.set_experiment(c.get('experiment_rebuild', c['experiment'] + '_REBUILD'))
clean = lambda s: s.replace(' ', '_').replace('=', '_')
for d in sorted(glob.glob('/work/runs/exp*/')):
    name = os.path.basename(d.rstrip('/')); log = os.path.join(d, 'log.jsonl'); mark = os.path.join(d, '.mlflow_logged')
    if not os.path.exists(log) or (os.path.exists(mark) and '--force' not in sys.argv): continue
    cfg = json.load(open(os.path.join(d, 'config.json'))); L = [json.loads(l) for l in open(log)]
    if len(L) < cfg['epochs'] and '--partial' not in sys.argv: continue
    with mlflow.start_run(run_name=name):
        mlflow.set_tags({'pipeline': 'rebuild-2026-12', 'split': 'patient-level', 'run_dir': name})
        mlflow.log_params({k: str(v)[:240] for k, v in cfg.items()})
        for r in L:
            m = {k: r[k] for k in ['train_loss', 'auc', 'spec_at_sens90', 'sens_eq_spec', 'minutes']}
            for k, v in r['per_class'].items(): m['auc_' + clean(k)] = v['auc']; m['bal_' + clean(k)] = v['sens_eq_spec']; m['spec90_' + clean(k)] = v['spec_at_sens90']
            for s, o in r.get('other', {}).items():
                for k in ['auc', 'spec_at_sens90', 'sens_eq_spec']: m[s + '_' + k] = o[k]
                for k, v in o['per_class'].items(): m[s + '_auc_' + clean(k)] = v['auc']; m[s + '_bal_' + clean(k)] = v['sens_eq_spec']
            mlflow.log_metrics(m, step=r['epoch'])
        b = max(L, key=lambda r: r['auc'])
        mlflow.log_metrics({'best_auc': b['auc'], 'best_spec_at_sens90': b['spec_at_sens90'], 'best_sens_eq_spec': b['sens_eq_spec'], 'best_epoch': b['epoch']})
        for f in ['config.json', 'log.jsonl', 'best_eval_preds.npz']:
            if os.path.exists(os.path.join(d, f)): mlflow.log_artifact(os.path.join(d, f))
        if '--no-checkpoints' not in sys.argv and os.path.exists(os.path.join(d, 'best.pt')): mlflow.log_artifact(os.path.join(d, 'best.pt'), artifact_path='checkpoints')
    open(mark, 'w').write('ok'); print('uploaded', name, 'best AUC', round(b['auc'], 4), flush=True)
print('done')
