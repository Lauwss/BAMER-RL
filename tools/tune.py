# -*- coding: utf-8 -*-
"""Optuna search: python tools/tune.py --config algo/configs/official_fixed.yaml"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import optuna
from algo.trainer import TrainConfig, Trainer


def score(summary, max_steps):
    """Penalize failures explicitly; never rank only successful episodes."""
    if not summary.per_episode:
        raise ValueError("Evaluation returned no episodes")
    return float(np.mean([episode.total_steps if episode.success else max_steps + 1
                          for episode in summary.per_episode]))


def main():
    parser = argparse.ArgumentParser(description="Optuna hyperparameter search")
    parser.add_argument('--config', required=True)
    parser.add_argument('--out-dir', default='algo/runs/optuna_fixed')
    parser.add_argument('--trials', type=int, default=20, help='Number of additional trials')
    parser.add_argument('--study-name', default='bamer_multiseed')
    parser.add_argument('--eval-seed', type=int, default=13579)
    parser.add_argument('--eval-seeds', type=int, default=3)
    parser.add_argument('--train-seeds', type=int, nargs='+', default=[0, 1, 2])
    args = parser.parse_args()
    if args.trials < 1 or args.eval_seeds < 1 or len(set(args.train_seeds)) != len(args.train_seeds):
        parser.error('trials and eval-seeds must be positive')
    root = Path(args.out_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    storage = 'sqlite:///' + (root / 'study.db').as_posix()
    study = optuna.create_study(study_name=args.study_name, storage=storage,
                                load_if_exists=True, direction='minimize',
                                sampler=optuna.samplers.TPESampler(seed=42),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5))
    # Prevent silently mixing incomparable objectives when resuming a study.
    signature = {'config': Path(args.config).read_text(encoding='utf-8'),
                 'eval_seed': args.eval_seed, 'eval_seeds': args.eval_seeds,
                 'train_seeds': args.train_seeds}
    previous = study.user_attrs.get('settings')
    if previous is not None and previous != signature:
        raise ValueError('Study settings differ; use a new study name or directory')
    study.set_user_attr('settings', signature)
    if not study.trials and args.study_name == 'bamer_multiseed':
        # Recheck the best candidate from the first fixed-map search.
        study.enqueue_trial({'lr': 0.0001861549522501015,
                             'stage1_eps_restart': 0.05622857004086232,
                             'target_sync_options': 500})
    seeds = [int(s) for s in np.random.default_rng(args.eval_seed).integers(0, 2**31 - 1, args.eval_seeds)]

    def objective(trial):
        cfg = TrainConfig.from_yaml(args.config)
        cfg.lr = trial.suggest_float('lr', 5e-5, 2e-4, log=True)
        cfg.stage1_eps_restart = trial.suggest_float('stage1_eps_restart', 0.01, 0.10)
        cfg.target_sync_options = trial.suggest_categorical('target_sync_options', [500, 1000, 2000])
        cfg.eval_every_options = 2000
        cfg.eval_mini_seeds = args.eval_seeds
        cfg.swanlab = False
        cfg.record_episodes = False
        seed_results = []
        for seed_index, train_seed in enumerate(args.train_seeds):
            cfg.seed = train_seed
            cfg.out_dir = str(root / args.study_name / f'trial_{trial.number:05d}' / f'seed_{train_seed}')
            trainer = Trainer(cfg)
            trainer._mini_eval_seeds = seeds
            best = {}
            last_step = None

            def report(step, summary):
                nonlocal last_step
                last_step = step
                # Only stage 1 uses the final policy and reward regime.
                if trainer.stage_name == 'stage0':
                    return
                value = score(summary, cfg.env_max_steps)
                if not best or value < best['value']:
                    best.update(step=step, value=value, success_rate=summary.success_rate,
                                mean_total_steps=summary.mean_total_steps)
                    # Same format as normal checkpoints; this file is not pruned.
                    trainer._save_checkpoint('best', final=True)
                    Path(cfg.out_dir, 'best_metrics.json').write_text(
                        json.dumps(best, indent=2), encoding='utf-8')

            trainer.eval_callback = report
            try:
                trainer.run()
                if last_step != trainer.agent.options_seen:
                    trainer._run_mini_eval()
            finally:
                trainer.monitor.finish()
            if not best:
                raise ValueError('No eligible evaluation; check training budget and stages')
            seed_results.append({'train_seed': train_seed, **best})
            trial.set_user_attr('seed_results', seed_results)
            # Compare candidates only after the same number of complete seed runs.
            trial.report(float(np.mean([x['value'] for x in seed_results])), seed_index + 1)
            if seed_index + 1 < len(args.train_seeds) and trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean([x['value'] for x in seed_results]))

    study.optimize(objective, n_trials=args.trials, gc_after_trial=True)
    print(json.dumps({'best_value': study.best_value, 'best_params': study.best_params,
                      'trial': study.best_trial.number}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
