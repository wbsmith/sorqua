#!/usr/bin/env python3
"""Parallel sweep runner for Apple Silicon.

Dispatches experiment configs across multiple worker processes.
Skips configs that already have metrics.json output (resumable).

Usage:
    python experiments/parallel_sweep.py --sweep p0 --workers 6
    python experiments/parallel_sweep.py --sweep p0 --dry-run
    python experiments/parallel_sweep.py --sweep p0 --results
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

PYTHON = str(Path.home() / "ml_venv" / "bin" / "python")
RUNNER = str(Path(__file__).resolve().parent / "run_experiment.py")
RUNNER_EXP2 = str(Path(__file__).resolve().parent / "exp2_full_ltn.py")
BASE_CONFIG = str(Path(__file__).resolve().parent.parent / "configs" / "baselines.yaml")
EXP2_CONFIG = str(Path(__file__).resolve().parent.parent / "configs" / "exp2.yaml")


def define_sweep_p0():
    configs = []
    for lam, delta, rho in itertools.product(
        [100, 400, 1000, 4000],
        ["loss_proxy", "centroid_sup"],
        [0.02, 0.05, 0.10],
    ):
        name = f"lam{lam}_d{delta}_rho{rho}"
        override = {
            "ewc": {"lambda": lam},
            "ltn": {"initial_sparsity": rho},
            "ltn_ewc": {"delta_mode": delta},
        }
        configs.append({
            "name": name,
            "method": "ltn_ewc",
            "override": override,
            "dataset": "permuted_mnist",
            "tasks": 5,
            "epochs": 3,
        })
    return configs


def define_sweep_p1a():
    """Memory module δ_write sweep."""
    configs = []
    for dw in [0.3, 0.5, 0.6, 0.7, 0.8]:
        name = f"dwrite_{dw}"
        configs.append({
            "name": name,
            "runner": "exp2",
            "override": {"memory": {"delta_write": dw}},
            "dataset": "permuted_mnist",
            "tasks": 5,
            "epochs": 3,
        })
    return configs


def define_sweep_p1e5():
    """Layer-specific θ sweep on best P0 config (λ=1000, centroid_sup, ρ=0.10).

    Goal: bring 85% FLOPs down toward 30% by controlling per-layer recruitment.
    θ_layer1 fixed at 0.8 (shared middle, sparsest).
    """
    configs = []
    for t0 in [0.6, 0.7, 0.8]:
        for t2 in [0.4, 0.5, 0.6]:
            name = f"t0_{t0}_t1_0.8_t2_{t2}"
            override = {
                "ewc": {"lambda": 1000},
                "ltn": {
                    "initial_sparsity": 0.10,
                    "threshold": [t0, 0.8, t2],
                },
                "ltn_ewc": {"delta_mode": "centroid_sup"},
            }
            configs.append({
                "name": name,
                "method": "ltn_ewc",
                "override": override,
                "dataset": "permuted_mnist",
                "tasks": 5,
                "epochs": 3,
            })
    return configs


def define_sweep_p1e5_rho05():
    """Follow-up: per-layer θ at ρ=0.05, centroid-sup and loss-proxy.

    Hypothesis: centroid-sup + layer-specific θ at ρ=0.05 can close the
    0.8% gap to dense EWC while staying at 30% FLOPs.
    """
    configs = []
    for t0 in [0.6, 0.7]:
        for t2 in [0.4, 0.5]:
            for delta in ["centroid_sup", "loss_proxy"]:
                dtag = "c" if delta == "centroid_sup" else "l"
                name = f"t0_{t0}_t2_{t2}_{dtag}_rho05"
                override = {
                    "ewc": {"lambda": 1000},
                    "ltn": {
                        "initial_sparsity": 0.05,
                        "threshold": [t0, 0.8, t2],
                    },
                    "ltn_ewc": {"delta_mode": delta},
                }
                configs.append({
                    "name": name,
                    "method": "ltn_ewc",
                    "override": override,
                    "dataset": "permuted_mnist",
                    "tasks": 5,
                    "epochs": 3,
                })
    return configs


def define_sweep_ternary_final():
    """Ternary refinements: ε=0.5 at η_s=0.05, plus full ternary with inhibitory.

    1. Does ε=0.5 push η_s=0.05 past 95.7%?
    2. Does adding inhibitory states (η_s- > 0) improve further?
    """
    base_ltn = {"initial_sparsity": 0.05, "threshold": [0.7, 0.8, 0.5]}
    base_ewc = {"lambda": 1000}
    configs = [
        # η_s=0.05 with ε=0.5
        {
            "name": "eta05_eps05",
            "method": "ltn_ewc",
            "override": {
                "ewc": base_ewc,
                "ltn": {**base_ltn, "eta_s_plus": 0.05, "eta_s_minus": 0.0,
                        "epsilon": 0.5},
                "ltn_ewc": {"delta_mode": "centroid_sup", "ternary": True},
            },
            "dataset": "permuted_mnist", "tasks": 5, "epochs": 3,
        },
        # Full ternary: η_s+=0.05, η_s-=0.005
        {
            "name": "full_inhib_005",
            "method": "ltn_ewc",
            "override": {
                "ewc": base_ewc,
                "ltn": {**base_ltn, "eta_s_plus": 0.05, "eta_s_minus": 0.005},
                "ltn_ewc": {"delta_mode": "centroid_sup", "ternary": True},
            },
            "dataset": "permuted_mnist", "tasks": 5, "epochs": 3,
        },
        # Full ternary: η_s+=0.05, η_s-=0.01
        {
            "name": "full_inhib_01",
            "method": "ltn_ewc",
            "override": {
                "ewc": base_ewc,
                "ltn": {**base_ltn, "eta_s_plus": 0.05, "eta_s_minus": 0.01},
                "ltn_ewc": {"delta_mode": "centroid_sup", "ternary": True},
            },
            "dataset": "permuted_mnist", "tasks": 5, "epochs": 3,
        },
        # Full ternary: η_s+=0.05, η_s-=0.02
        {
            "name": "full_inhib_02",
            "method": "ltn_ewc",
            "override": {
                "ewc": base_ewc,
                "ltn": {**base_ltn, "eta_s_plus": 0.05, "eta_s_minus": 0.02},
                "ltn_ewc": {"delta_mode": "centroid_sup", "ternary": True},
            },
            "dataset": "permuted_mnist", "tasks": 5, "epochs": 3,
        },
        # Full ternary + ε=0.5: η_s+=0.05, η_s-=0.01
        {
            "name": "full_inhib_01_eps05",
            "method": "ltn_ewc",
            "override": {
                "ewc": base_ewc,
                "ltn": {**base_ltn, "eta_s_plus": 0.05, "eta_s_minus": 0.01,
                        "epsilon": 0.5},
                "ltn_ewc": {"delta_mode": "centroid_sup", "ternary": True},
            },
            "dataset": "permuted_mnist", "tasks": 5, "epochs": 3,
        },
    ]
    return configs


def define_sweep_cifar100_resnet():
    """Split-CIFAR-100 with frozen ResNet-18: full 20-task comparison."""
    cfg = "configs/cifar100_resnet.yaml"
    ds = "split_cifar100_resnet"
    configs = [
        {
            "name": "dense_sgd",
            "method": "dense_sgd",
            "config": cfg, "dataset": ds, "tasks": 20, "epochs": 10,
        },
        {
            "name": "ewc",
            "method": "ewc",
            "config": cfg, "dataset": ds, "tasks": 20, "epochs": 10,
        },
        {
            "name": "binary_ltn_ewc",
            "method": "ltn_ewc",
            "config": cfg,
            "override": {
                "ewc": {"lambda": 1000},
                "ltn": {"initial_sparsity": 0.05, "threshold": [0.7, 0.5]},
                "ltn_ewc": {"delta_mode": "centroid_sup", "ternary": False},
            },
            "dataset": ds, "tasks": 20, "epochs": 10,
        },
        {
            "name": "ternary_ltn_ewc",
            "method": "ltn_ewc",
            "config": cfg,
            "override": {
                "ewc": {"lambda": 1000},
                "ltn": {"initial_sparsity": 0.05, "eta_s_plus": 0.05,
                        "epsilon": 0.5},
                "ltn_ewc": {"delta_mode": "centroid_sup", "ternary": True},
            },
            "dataset": ds, "tasks": 20, "epochs": 10,
        },
        {
            "name": "ternary_ltn_ewc_inhib",
            "method": "ltn_ewc",
            "config": cfg,
            "override": {
                "ewc": {"lambda": 1000},
                "ltn": {"initial_sparsity": 0.05, "eta_s_plus": 0.05,
                        "eta_s_minus": 0.01, "epsilon": 0.5},
                "ltn_ewc": {"delta_mode": "centroid_sup", "ternary": True},
            },
            "dataset": ds, "tasks": 20, "epochs": 10,
        },
        {
            "name": "binary_ltn_ewc_lp",
            "method": "ltn_ewc",
            "config": cfg,
            "override": {
                "ewc": {"lambda": 1000},
                "ltn": {"initial_sparsity": 0.05, "threshold": [0.7, 0.5]},
                "ltn_ewc": {"delta_mode": "loss_proxy", "ternary": False},
            },
            "dataset": ds, "tasks": 20, "epochs": 10,
        },
    ]
    return configs


def define_sweep_ternary_tune():
    """Ternary η_s sweep to find commitment-capable accumulation rate.

    Problem: η_s=0.001 with λ=0.99 gives steady-state s≈0.05 — never
    reaches committed at |s|>=0.99. Sweep η_s to find the rate where
    strong co-activations can commit while weak ones stay provisional.
    Also test lower seal threshold (ε=0.5 → commit at |s|>=0.5).
    """
    base_ltn = {"initial_sparsity": 0.05, "threshold": [0.7, 0.8, 0.5]}
    base_ewc = {"lambda": 1000}
    configs = []

    # η_s sweep (excitatory only, ε=0.01)
    for eta in [0.005, 0.01, 0.02, 0.05]:
        name = f"eta_{eta}"
        configs.append({
            "name": name,
            "method": "ltn_ewc",
            "override": {
                "ewc": base_ewc,
                "ltn": {**base_ltn, "eta_s_plus": eta, "eta_s_minus": 0.0},
                "ltn_ewc": {"delta_mode": "centroid_sup", "ternary": True},
            },
            "dataset": "permuted_mnist",
            "tasks": 5,
            "epochs": 3,
        })

    # Lower seal threshold (ε=0.5 → commit at |s|>=0.5)
    for eta in [0.001, 0.005, 0.01]:
        name = f"eta_{eta}_eps05"
        configs.append({
            "name": name,
            "method": "ltn_ewc",
            "override": {
                "ewc": base_ewc,
                "ltn": {**base_ltn, "eta_s_plus": eta, "eta_s_minus": 0.0,
                        "epsilon": 0.5},
                "ltn_ewc": {"delta_mode": "centroid_sup", "ternary": True},
            },
            "dataset": "permuted_mnist",
            "tasks": 5,
            "epochs": 3,
        })

    return configs


def define_sweep_cifar100():
    """Split-CIFAR-100: key configs from Permuted-MNIST transferred."""
    cifar_cfg = "configs/cifar100.yaml"
    configs = [
        {
            "name": "dense_sgd",
            "method": "dense_sgd",
            "config": cifar_cfg,
            "dataset": "split_cifar100",
            "tasks": 20,
            "epochs": 20,
        },
        {
            "name": "ewc",
            "method": "ewc",
            "config": cifar_cfg,
            "dataset": "split_cifar100",
            "tasks": 20,
            "epochs": 20,
        },
        {
            "name": "ltn_ewc_balanced",
            "method": "ltn_ewc",
            "config": cifar_cfg,
            "override": {
                "ewc": {"lambda": 1000},
                "ltn": {"initial_sparsity": 0.05, "threshold": [0.7, 0.8, 0.5]},
                "ltn_ewc": {"delta_mode": "centroid_sup"},
            },
            "dataset": "split_cifar100",
            "tasks": 20,
            "epochs": 20,
        },
        {
            "name": "ltn_ewc_efficient",
            "method": "ltn_ewc",
            "config": cifar_cfg,
            "override": {
                "ewc": {"lambda": 1000},
                "ltn": {"initial_sparsity": 0.05, "threshold": [0.7, 0.8, 0.5]},
                "ltn_ewc": {"delta_mode": "loss_proxy"},
            },
            "dataset": "split_cifar100",
            "tasks": 20,
            "epochs": 20,
        },
    ]
    return configs


def define_sweep_cifar100_pilot():
    """5-task pilot of Split-CIFAR-100 to calibrate epochs and params."""
    cifar_cfg = "configs/cifar100.yaml"
    configs = [
        {
            "name": "dense_sgd_5t",
            "method": "dense_sgd",
            "config": cifar_cfg,
            "dataset": "split_cifar100",
            "tasks": 5,
            "epochs": 20,
        },
        {
            "name": "ewc_5t",
            "method": "ewc",
            "config": cifar_cfg,
            "dataset": "split_cifar100",
            "tasks": 5,
            "epochs": 20,
        },
        {
            "name": "ltn_ewc_balanced_5t",
            "method": "ltn_ewc",
            "config": cifar_cfg,
            "override": {
                "ewc": {"lambda": 1000},
                "ltn": {"initial_sparsity": 0.05, "threshold": [0.7, 0.8, 0.5]},
                "ltn_ewc": {"delta_mode": "centroid_sup"},
            },
            "dataset": "split_cifar100",
            "tasks": 5,
            "epochs": 20,
        },
        {
            "name": "ltn_ewc_efficient_5t",
            "method": "ltn_ewc",
            "config": cifar_cfg,
            "override": {
                "ewc": {"lambda": 1000},
                "ltn": {"initial_sparsity": 0.05, "threshold": [0.7, 0.8, 0.5]},
                "ltn_ewc": {"delta_mode": "loss_proxy"},
            },
            "dataset": "split_cifar100",
            "tasks": 5,
            "epochs": 20,
        },
    ]
    return configs


def define_sweep_ternary():
    """Ternary 3-way comparison on Permuted-MNIST.

    Binary LTN+EWC (baseline) vs ternary excitatory-only vs full ternary.
    Uses best binary config (λ=1000, centroid-sup, ρ=0.05, θ=[0.7,0.8,0.5]).
    """
    base = {
        "ewc": {"lambda": 1000},
        "ltn": {"initial_sparsity": 0.05, "threshold": [0.7, 0.8, 0.5]},
        "ltn_ewc": {"delta_mode": "centroid_sup"},
    }

    configs = [
        {
            "name": "binary_baseline",
            "method": "ltn_ewc",
            "override": {**base, "ltn_ewc": {**base["ltn_ewc"], "ternary": False}},
            "dataset": "permuted_mnist",
            "tasks": 5,
            "epochs": 3,
        },
        {
            "name": "ternary_excitatory",
            "method": "ltn_ewc",
            "override": {
                **base,
                "ltn": {**base["ltn"], "eta_s_plus": 0.001, "eta_s_minus": 0.0},
                "ltn_ewc": {**base["ltn_ewc"], "ternary": True},
            },
            "dataset": "permuted_mnist",
            "tasks": 5,
            "epochs": 3,
        },
        {
            "name": "ternary_full",
            "method": "ltn_ewc",
            "override": {
                **base,
                "ltn": {**base["ltn"], "eta_s_plus": 0.001, "eta_s_minus": 0.0001},
                "ltn_ewc": {**base["ltn_ewc"], "ternary": True},
            },
            "dataset": "permuted_mnist",
            "tasks": 5,
            "epochs": 3,
        },
    ]
    return configs


SWEEPS = {
    "p0": define_sweep_p0,
    "p1a": define_sweep_p1a,
    "p1e5": define_sweep_p1e5,
    "p1e5_rho05": define_sweep_p1e5_rho05,
    "cifar100": define_sweep_cifar100,
    "cifar100_pilot": define_sweep_cifar100_pilot,
    "ternary": define_sweep_ternary,
    "ternary_tune": define_sweep_ternary_tune,
    "ternary_final": define_sweep_ternary_final,
    "cifar100_resnet": define_sweep_cifar100_resnet,
}


def run_one(cfg: dict, output_base: str) -> dict:
    output_dir = str(Path(output_base) / cfg["name"])

    if (Path(output_dir) / "metrics.json").exists():
        with open(Path(output_dir) / "run_info.json") as f:
            info = json.load(f)
        return {"name": cfg["name"], "skipped": True, **info}

    if cfg.get("runner") == "exp2":
        cmd = [
            PYTHON, RUNNER_EXP2,
            "--config", cfg.get("config", EXP2_CONFIG),
            "--dataset", cfg.get("dataset", "permuted_mnist"),
            "--output", output_dir,
            "--run_name", cfg["name"],
            "--device", "cpu",
        ]
    else:
        cmd = [
            PYTHON, RUNNER,
            "--method", cfg["method"],
            "--config", cfg.get("config", BASE_CONFIG),
            "--dataset", cfg.get("dataset", "permuted_mnist"),
            "--output_dir", output_dir,
            "--run_name", cfg["name"],
            "--device", "cpu",
        ]

    if cfg.get("override"):
        cmd += ["--override", json.dumps(cfg["override"])]
    if cfg.get("tasks"):
        cmd += ["--tasks", str(cfg["tasks"])]
    if cfg.get("epochs"):
        cmd += ["--epochs", str(cfg["epochs"])]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)

    if result.returncode != 0:
        return {
            "name": cfg["name"],
            "error": result.stderr[-500:] if result.stderr else "unknown",
        }

    try:
        with open(Path(output_dir) / "run_info.json") as f:
            info = json.load(f)
        return {"name": cfg["name"], "skipped": False, **info}
    except Exception as e:
        return {"name": cfg["name"], "error": str(e)}


def show_results(sweep_name: str, output_base: str):
    results = []
    base = Path(output_base)
    for d in sorted(base.iterdir()):
        info_path = d / "run_info.json"
        if info_path.exists():
            with open(info_path) as f:
                info = json.load(f)
            results.append(info)

    if not results:
        print("No results found.")
        return

    results.sort(key=lambda r: r.get("avg_accuracy", 0), reverse=True)

    print(f"\n{'='*80}")
    print(f"SWEEP: {sweep_name} ({len(results)} configs)")
    print(f"{'='*80}")
    print(f"{'Run Name':<35} {'Acc':>8} {'BWT':>8} {'FLOPs':>7} {'Time':>7}")
    print("-" * 80)

    for r in results:
        flops = f"{r['flops_ratio']:.4f}" if r.get("flops_ratio") else "  —"
        elapsed = f"{r['elapsed_seconds']:.0f}s" if r.get("elapsed_seconds") else "—"
        print(
            f"{r.get('run_name', '?'):<35} "
            f"{r.get('avg_accuracy', 0):>8.4f} "
            f"{r.get('backward_transfer', 0):>+8.4f} "
            f"{flops:>7} "
            f"{elapsed:>7}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep", required=True, choices=list(SWEEPS))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--results", action="store_true")
    args = parser.parse_args()

    output_base = args.output or f"results/{args.sweep}_sweep"

    if args.results:
        show_results(args.sweep, output_base)
        return

    configs = SWEEPS[args.sweep]()

    # Filter already-completed
    pending = []
    skipped = 0
    for cfg in configs:
        out = Path(output_base) / cfg["name"] / "metrics.json"
        if out.exists():
            skipped += 1
        else:
            pending.append(cfg)

    print(f"Sweep: {args.sweep}")
    print(f"Total: {len(configs)}, Pending: {len(pending)}, Skipped: {skipped}")
    print(f"Workers: {args.workers}")
    print(f"Output: {output_base}")

    if args.dry_run:
        print("\nWould run:")
        for cfg in pending:
            override_str = json.dumps(cfg.get("override", {}))
            method = cfg.get("method", cfg.get("runner", "?"))
            print(f"  {cfg['name']}: {method} {override_str}")
        return

    if not pending:
        print("\nAll configs already complete. Use --results to view.")
        return

    print(f"\nStarting {len(pending)} runs across {args.workers} workers...\n")

    completed = 0
    errors = 0

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(run_one, cfg, output_base): cfg
            for cfg in pending
        }

        for future in as_completed(futures):
            cfg = futures[future]
            try:
                result = future.result()
                if "error" in result:
                    print(f"  FAIL {result['name']}: {result['error'][:100]}")
                    errors += 1
                else:
                    acc = result.get("avg_accuracy", 0)
                    print(f"  DONE {result['name']}: acc={acc:.4f}")
                    completed += 1
            except Exception as e:
                print(f"  FAIL {cfg['name']}: {e}")
                errors += 1

    print(f"\nCompleted: {completed}, Errors: {errors}, Skipped: {skipped}")
    print(f"\nResults: python experiments/parallel_sweep.py --sweep {args.sweep} --results")


if __name__ == "__main__":
    main()
