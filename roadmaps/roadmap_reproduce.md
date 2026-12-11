# Roadmap: Reproduce IBRL / RLPD / RFT on Robomimic Square (pixel), JAX port

Target: Fig. "Square (pixel)" in the IBRL paper, success rate vs. interaction steps (0–500k).

| Method | Paper success @500k (read off the plot) |
|---|---|
| IBRL | ~0.85 |
| RLPD | ~0.53 (still rising) |
| RFT  | ~0.35 |
| BC (dashed line) | ~0.33 |

Authors' framework: **PyTorch** (torch 2.1 + a C++/libtorch replay buffer). This repo now also has a
**JAX/Flax port** (`jax_ibrl/`, `train_rl_jax.py`, `train_bc_jax.py`), which is what the sweep runs.
The torch code is kept untouched as the numerical reference.

Hardware: 2× RTX 4090 (24 GB), **both used** (GPU1 first, then GPU0). 20 CPU cores, 62 GB RAM.

Status: **S0–S8 done. Ready to launch (S9).**

---

## Final command

```bash
cd /home/kevinlien/ibrl
.venv-jax/bin/python scripts/launch_sweep.py \
    --config   scripts/sweeps/square_pixel.yaml \
    --run_root exps/reproduce/square_pixel \
    --seed 1 2 3
```
Optional: `--gpus 1` (GPU1 only), `--methods ibrl rlpd`, `--max_concurrent N`, `--dry_run`.

Every 30 s it prints one row per run: GPU, phase, step, **SPS (last 30 s)**, SPS (avg),
**latest eval success** (and the step it was measured at), best eval, elapsed, ETA. It also shows
memory/util for both GPUs and free host RAM, plus the mean latest eval per method. The eval column
changes every 10k env steps (paper protocol: 50 episodes / 10k steps). Everything is also appended to
`<run_root>/dashboard.log`. Ctrl-C (or `kill`) stops all runs. Re-running the same command resumes
and skips finished runs. When it ends: `summary.csv` + `curves.png` (mean ± std over seeds).

All hyperparameters (shared + per method + prereq jobs) live in `scripts/sweeps/square_pixel.yaml`.

### Schedule and expected time
- Jobs: `prereq/bc` (IBRL's BC policy), `prereq/rft_pretrain` (RFT init), then 3 methods × 3 seeds.
- Max 6 at once (3 per GPU). RLPD starts immediately. IBRL waits for BC (~1.5–2 h). RFT waits for pretraining.
- Measured: ~12–15 env-steps/s per run with 3–4 runs on a GPU, and a 50-episode eval ≈ 90–110 s.
  That's ≈ 10–11 h per run.
- **Expected total ≈ 18–22 h** (two waves of runs). GPU-bound: more runs per GPU would not be faster.

---

## What changed vs. the authors' setup (and why)

| Item | Authors | Here | Why |
|---|---|---|---|
| Framework | PyTorch | JAX/Flax port (torch kept as reference) | requested |
| Data + BC/RFT checkpoints | Google Drive zip | **regenerated**: Square-PH `low_dim_v141.hdf5` (robomimic v1.4.1, Stanford mirror) → `tools/dataset_states_to_obs.py` (224 render → 96 AA-bicubic) | Drive file is gone (HTTP 404) |
| BC policy for IBRL | released `model0.pt` | trained by the sweep (`prereq/bc`, same recipe: 20×10k steps, ResNet18-GN) | not downloadable |
| RFT pretrained agent | released `square_pretrain/model0.pt` | trained by the sweep (`prereq/rft_pretrain`, `run.sh` recipe: 10×10k BC steps) | not downloadable |
| Checkpoint picked for BC / pretrain | `model0.pt` (a top-k slot) | best eval score | the slot file isn't necessarily the best |
| Python env | conda, py3.9 | `uv`: `.venv` (py3.9, torch ref), `.venv-jax` (py3.11, JAX 0.4.38 / flax 0.10.2 / optax 0.2.4) | no conda; torch 2.1's cuDNN 8 clashes with JAX's cuDNN 9 |
| robosuite in `.venv-jax` | 1.4.1 | 1.4.1 + one-line py3.11 fix (`tools/setup/patch_robosuite_py311.sh`: `collections.abc.Iterable`) | py ≥ 3.10 removed `collections.Iterable` |
| robomimic (data conversion only) | — | v0.4.0 | v0.3.0 hard-imports mujoco_py |
| W&B | on | off (logs: train.log, eval.csv, progress.json, log.pkl) | no account needed |
| Eval workers per run | 10 | 5 (`eval_num_proc`) | each worker needs ~0.4 GB GPU for EGL. Same protocol (50 episodes, same seeds) |
| Matmul precision | fp32 (TF32 for conv) | XLA default (TF32-class) | measured: `highest` is only ~10% slower, so no meaningful speed/accuracy trade-off |

No algorithmic or hyperparameter changes.

---

## S0: Pre-flight `[x]`
- [x] 2× RTX 4090, driver 580 (CUDA 13), complete CUDA toolkit at `/usr/local/cuda-12.4` (12.2 is incomplete)
- [x] EGL/OSMesa/GLEW libs present, `uv` at `~/.local/bin/uv`, gcc 13.3, Ubuntu 24.04

## S1: Environments `[x]`
- [x] `.venv` (torch reference): py3.9, torch 2.1.0+cu121, `requirements.txt` minus metaworld/mujoco-py/evdev/pynput, robosuite@de64fa59 (1.4.1), robomimic 0.4.0 (+huggingface_hub, tensorboardX, egl_probe)
- [x] `.venv-jax`: py3.11, `jax[cuda12]==0.4.38`, flax 0.10.2, optax 0.2.4, numpy 1.26, mujoco 3.1.3, robosuite 1.4.1 (`--no-deps` + termcolor, patched)

## S2: Build C++ replay (`rela`, torch reference only) `[x]`
- [x] `cd common_utils && CUDA_HOME=/usr/local/cuda-12.4 PATH=/usr/local/cuda-12.4/bin:$PATH make`

## S3: Data `[x]`
- [x] Release zip: **gone** (Drive 404, no mirror found)
- [x] `release/data/robomimic/square/raw/low_dim_v141.hdf5` (200 demos) from
  `http://downloads.cs.stanford.edu/downloads/rt_benchmark/square/ph/low_dim_v141.hdf5`
- [x] `tools/dataset_states_to_obs.py --camera_names agentview robot0_eye_in_hand --image_size 224 --obs_size 96`
  → `processed_data96.hdf5` (1.7 GB). **Rewards match the source on 200/200 demos.** First 50 demos: 7451 steps, avg length 149.

## S4: `.env` + rendering placement `[x]`
- [x] `MUJOCO_GL=egl`, `OMP_NUM_THREADS=1`, `XLA_PYTHON_CLIENT_PREALLOCATE=true`, `XLA_PYTHON_CLIENT_MEM_FRACTION=0.10` (fixed 2.4 GB pool per run), …
- [x] The launcher sets `CUDA_VISIBLE_DEVICES` and `MUJOCO_EGL_DEVICE_ID` per run. Verified with nvidia-smi that each run's CUDA **and** EGL contexts are on its assigned GPU.

## S5: Torch reference smoke tests `[x]`
| Test | Result |
|---|---|
| BC, 300 steps + 10-ep eval | runs end-to-end, 24 ms/update |
| IBRL / RLPD / RFT (incl. pretrain → finetune), 2k steps, 3 concurrent | all complete. 15–19 env-steps/s per run. Update 57–80 ms |

Notes: `train_rl.py`/`train_bc.py` end with `assert False` (exit 1 even on success). RFT's
`bc_loss_dynamic` works because `batch.obs` returns a fresh dict on each access.

## S6: JAX port + verification `[x]`
| Check | Result |
|---|---|
| Resize (`jax_ibrl/resize.py`) vs torchvision AA-bicubic | 99.99% pixels identical, max err 1/255 |
| Env wrapper at demo-0 state vs dataset frame | image mean err 0.0015/255, proprio 1e-7, orientation correct |
| Replay (`jax_ibrl/replay.py`) vs C++ `rela` | n-step reward, bootstrap, next-obs index identical (incl. T < n, timeouts) |
| Converted torch weights → flax (`tools/parity/`) | ViT feat, actor μ, q1/q2, BC action, critic loss, actor loss: max rel err ≤ 6e-6. Param trees match |
| Random-shift aug | JAX = exact integer crop. torch grid_sample differs from that crop by ≤ 0.003/255 |

Kept torch semantics: IBRL picks with the *target* critic, target actor bootstraps with dropout on,
the actor loss uses pre-update encoder features, the RFT ratio is computed in eval mode, and so on (see `jax_ibrl/agent.py` header).

## S7: Launcher + sweep config `[x]`
- [x] `scripts/sweeps/square_pixel.yaml`: shared settings + full per-method hyperparameters + prereq jobs
- [x] `scripts/launch_sweep.py`: dependency-aware scheduling, multi-GPU placement (least-loaded GPU), per-GPU cap, RAM guard, 30 s dashboard, resume, SIGINT/SIGTERM-safe, `summary.csv` + `curves.png`
- [x] End-to-end `--smoke` on GPU1 and on GPUs 0+1: all jobs pass

## S8: Throughput + concurrency sizing `[x]`
| Measurement | Value |
|---|---|
| GPU update (alone): IBRL / RLPD / RFT | 33 / 23 / 32 ms |
| BC train step (batch 256) | 18 ms → 200k steps ≈ 1 h of GPU |
| Unlimited JAX allocator | grows to 5–9 GB/run → 9 runs on one GPU OOM'd, and EGL segfaulted |
| Fixed pool needed per run | 2.4 GB (no slowdown vs unlimited) |
| EGL context per eval worker | ~0.4 GB GPU |
| 3 runs + BC/pretrain on GPU1 (verify run) | peak 16.2 GB / 24 GB, no failures |
| Per-run throughput (4 runs on one GPU) | ~12 env-steps/s while training. 50-ep eval ≈ 90–110 s |
| Host RAM | ~3 GB per run + replay up to 5–8 GB when full → cap 6 runs total |

Decision: `gpus: [1, 0]`, `max_concurrent_per_gpu: 3`, `max_concurrent: 6`, `eval_num_proc: 5`.

## S9: Launch + analysis `[ ]`
- [ ] Run the final command (≈ 18–22 h)
- [ ] `curves.png` vs. paper. Pass criterion: IBRL clearly above RLPD/RFT for most of training, ≈0.8+ at 500k.
- [ ] Sanity checks while it runs: `prereq/bc` final 100-episode score should be near the paper's BC line (~0.33). IBRL's `actor/bc_train` should start high and drop as RL improves.

---

# Square (state): JAX port `[x]` ready to launch

Target: Fig. 4 "Square (state)" (x-axis to 300k): IBRL ~0.95, RLPD ~0.27, RFT ~0.04, BC ~0.57.

```bash
.venv-jax/bin/python scripts/launch_sweep.py \
    --config   scripts/sweeps/square_state.yaml \
    --run_root exps/reproduce/square_state \
    --seed 1 2 3
```
Jobs: `prereq/bc_state` (MLP BC, 200k steps), then IBRL (needs the BC policy), RLPD, and RFT
(BC-pretrains 5×10k inside its own run, as in the authors' README). `num_train_step` is 500k on request;
the paper used 300k.

| Item | Done / result |
|---|---|
| Networks: `nets.MLPPolicy` (FcActor / StateBcPolicy), `nets.MultiFcQ` (RED-Q, bias [1,n,1], shared LN) | parity vs torch with converted weights: max rel err ≤ 5e-7. Init distributions match (`tools/parity/{dump_torch_state,check_jax_state}.py`) |
| `jax_ibrl/state_agent.py`: forward_k random 2-of-5 subset, `ibrl_soft` (β=10, also sampled in eval), UTD 2.5 via `lax.scan` over 5 critic steps + 1 actor step | follows `rl/q_agent.py` line by line |
| Env `use_state=1`: [eef_pos, eef_quat, gripper_qpos, object-state] ×3, no renderer | equals the dataset at demo states (max err 1.5e-7). Open-loop demo replay succeeds. **7.0 ms/step** |
| Replay: state demos + `flat=True` vectorised sampling | identical samples to the per-episode path. 0.02 ms/batch |
| `train_bc.py use_state=1` (grad_clip 100, dropout 0.5, no aug) | smoke OK |
| Launcher `--smoke` (bc_state, ibrl, rlpd, rft with in-run pretrain) | all done, exit 0 |
| Update round (5 critic + 1 actor), batch 256 | JAX 9.9 ms vs torch 14.5 ms |

Kept torch quirks: RFT-state's reference actor is the *pre-pretraining* (random) actor, because
`ref_agent` is copied in `Workspace.__init__` before `pretrain_policy()`. Not ported: the extra
"greedy" eval that the torch code logs for `ibrl_soft` (it is not the plotted score).
