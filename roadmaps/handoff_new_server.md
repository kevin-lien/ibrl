# 交接：在新 server 上接手 IBRL（JAX）專案

寫給：在新機器上接手這個 repo 的 Claude。寫於 2026-12-11，原機器是 rllab1015。
之後每次回覆使用者都要用**繁體中文**。

---

## 0. 使用者的規則（一定要遵守）

1. **沒有使用者明確同意，不要啟動任何訓練、評估或 GPU 工作**，連 smoke test 也一樣。實驗室的機器是共用的：原本那台的 CPU 學長要拿來跑 paper 實驗，所以我們才搬走。開跑前先說清楚會用哪張 GPU、幾個 process、大概跑多久，等使用者說好再跑。
2. 跑之前先用 `nvidia-smi`、`uptime`、`ps -eo user,pcpu --sort=-pcpu | head` 看別人有沒有在用，並把結果告訴使用者。
3. **不要自己 commit 或 push**，使用者會自己用 VS Code 的 sidebar 處理。
4. 所有超參數都要寫在 config（`scripts/sweeps/*.yaml`）裡。指令只能吃 `--config`、`--run_root`、`--seed`。環境變數放在 `.env`。
5. Dashboard 要顯示 SPS 和成功率（`scripts/launch_sweep.py` 已經做好了）。進度記在 `roadmaps/roadmap_reproduce.md`。
6. 使用者只是問問題時，不要跑很久的指令。

---

## 1. 在新機器上重建環境

需要的條件：NVIDIA driver 能跑 CUDA 12（原機器是 580.x）、`uv`、`git`。

```bash
git clone https://github.com/kevin-lien/ibrl.git ~/ibrl && cd ~/ibrl
git submodule update --init                     # common_utils/pybind11（只有 torch 參考實作要用）

# JAX 環境（sweep 用的就是這個）：Python 3.11，套件版本完全照原機器
uv venv --python 3.11 .venv-jax
uv pip install --python .venv-jax/bin/python --no-deps -r tools/setup/requirements-jax.txt
bash tools/setup/patch_robosuite_py311.sh       # robosuite 1.4.1 在 py3.11 的一行修正

cp .env.example .env                            # 把 /home/USER/ibrl 改成這台機器的路徑
```

接著做檢查，這些都不用 GPU、幾秒就結束：

```bash
.venv-jax/bin/python -c "import jax, flax, optax, robosuite, mujoco; print(jax.__version__, robosuite.__version__, mujoco.__version__)"
# 預期輸出：0.4.38 1.4.1 3.1.3
```

`jax.devices()` 會碰到 GPU，要等使用者同意後再跑。

torch 參考環境 `.venv` 不用裝。它只在做 parity 檢查時需要，裝法寫在 roadmap 的 S1。

---

## 2. 不在 git 裡、要從舊機器複製的東西

這些檔案都被 `.gitignore` 排除了。請使用者在**舊機器**上執行下面的指令。用 `nice`/`ionice` 是為了不影響學長：

```bash
cd ~/ibrl
NEW=user@新機器:~/ibrl
# 1. 資料集（必要，1.6 GB）：state 和 pixel 的 sweep 都從這個檔案讀 demo
nice -n 19 ionice -c3 rsync -a --info=progress2 release/data/ $NEW/release/data/
# 2. BC 老師 checkpoint（必要，每個 8.4 MB）
nice -n 19 ionice -c3 rsync -aR \
  exps/reproduce/square_state/prereq/bc_state/ \
  exps/reproduce/square_state_teacher/weak/prereq/bc_weak10/ $NEW/
# 3. 舊實驗的完整結果（選用，約 4.2 GB）：只有要重畫舊圖或跟舊曲線比較時才需要
#    只搬 csv/json 就夠了，不需要 checkpoint：
nice -n 19 ionice -c3 rsync -a --include='*/' --include='*.csv' --include='*.json' --include='*.yaml' \
  --exclude='*' exps/ $NEW/exps/
```

資料集是怎麼做出來的：Square-PH `low_dim_v141.hdf5`（Stanford mirror）經過 `tools/dataset_states_to_obs.py` 轉換，詳見 roadmap 的 S3。重新產生要 render，比直接複製慢很多。

---

## 3. 目前的結果（詳見 `reports/`）

所有實驗都是 Square（state 輸入）、500k env steps、TD3 + RED-Q（5 個 head，隨機取 2 個的 min）。UTD 對所有方法都一樣：每 2 個 env step 做 5 次 critic update，也就是 critic UTD 2.5。

- **重現完成**（`reports/square_state_report.md`）：IBRL、RLPD、RFT 各 3 個 seed，和論文的結果一致。
- **Q-filter 消融**（`reports/square_state_qfilter_report.md`）：把 Q filter 換成與 Q 無關的擲硬幣。
  - random 50% 和 random 48.4%（跟 IBRL 實際的老師比例相同）**不比 soft IBRL 差**。
  - AUC：random 0.818 ± 0.014，IBRL 0.790 ± 0.014，Welch t-test p = 0.04，random 反而比較好。
- **強老師 × 選擇規則**（`reports/square_state_teacher_partial_report.md`，2 個 seed，跑到約 330k 就停了）：

  | 方法 | 有老師的 eval | 只評 learner | 老師比例 |
  |---|---|---|---|
  | hard Q filter | 0.84 | 0.69 | 0.51 |
  | soft Q filter | 0.93 | 0.84 | 0.48 |
  | random 50% | 0.95 | 0.87 | 0.50 |

  老師比例差不多時，hard 明顯比較差；soft 和 random 打平。
- **弱老師**：BC 只用 10 條 demo 訓練，成功率 0.13，checkpoint 在 `bc_weak10`。sweep 還沒跑。

**評估方式的重點**：IBRL 類方法在 eval 時預設讓老師也能出手，這跟論文一樣。設定 `eval_learner_only: 1` 之後，每次 eval 還會在同樣的 50 個初始狀態上只評 RL actor，結果寫到 `eval_learner.csv`。新實驗兩種都要記錄。

---

## 4. 下一個實驗：IBRL vs IBRL random vs 我們的方法

使用者會再提供完整的方法說明，下面是目前已知的部分，有不清楚的地方要問使用者。

**我們的方法：老師比例依學生能力調整**

- **探測 episode**：每 M 個 episode，有一個完全由學生（RL actor）執行。只有探測 episode 會更新學生成功率的 EMA：s̄ ← (1 − α)·s̄ + α·succ，初始 s̄ = 0。不使用 eval 的結果。
- **其他 episode**：每一步獨立抽樣 z_t ~ Bernoulli(p_e)，其中 p_e = p0 · f(s̄)。抽到 1 就執行老師的動作，跟 `ibrl_random` 的做法一樣。
- **四個變體**：

  | 組 | f(s̄) | p0 |
  |---|---|---|
  | E1 | 1 − s̄ | 預設 |
  | E2 | clip((s_T − s̄)/s_T, 0, 1)，s_T 是老師的成功率 | 預設 |
  | E3 | (1 − s̄)² | 預設 |
  | E4 | 1 − s̄ | 0.8 |

- **A6（AEG）**：根據學生和老師動作的 advantage 差來調 λ。細節等使用者提供。

**比較組（建議）**：`ibrl_soft`（β = 10，論文在 state 上的預設）、`ibrl_rand50`、E1–E4，加上 learner-only eval。其餘設定照 `scripts/sweeps/square_state_teacher_strong.yaml`。

**實作提示**

- 動作選擇在 `jax_ibrl/state_agent.py` 的 `_select`（約第 93 行）。`ibrl_random` 用的 `cfg.random_bc_prob` 是 jit 時的固定常數，排程方法的 p 會隨 episode 改變，必須改成 traced 參數傳進 `_act`，否則每換一個 p 就要重新 compile。
- 要先跟使用者確認的設計問題：
  - TD bootstrap（`_update` 約第 141–144 行）要用什麼規則？`ibrl_random` 目前在 acting 和 bootstrap 都用同一個擲硬幣。
  - eval 是否只評 learner？
- 探測 episode 的成功率、s̄、p_e 每個 log step 都要記下來（例如 `teacher/p`、`teacher/ema_succ`），dashboard 上也要顯示。
- 新方法寫成新的 `act_method`，所有新超參數（M、α、p0、f、s_T）都放進 yaml。

**怎麼跑**（要先得到使用者同意）

```bash
.venv-jax/bin/python scripts/launch_sweep.py --config <yaml> --run_root <dir> --seed 1 2 --dry_run   # 只列出要跑的工作，不會真的跑
.venv-jax/bin/python scripts/launch_sweep.py --config <yaml> --run_root <dir> --seed 1 2 --smoke     # 先問過再跑
.venv-jax/bin/python tools/analysis/square_state_report.py teacher   # 用 CPU 畫圖，不需要 GPU
```

---

## 5. 踩過的坑

- **速度瓶頸在 CPU（MuJoCo），不在 GPU。** 一個 state run 端到端約 27–35 SPS，500k 步要 4–5 小時，GPU 利用率很低。每個 run 大約佔 2.8 GB GPU 記憶體和 1 顆以上的 CPU 核心，eval 時還會多開 5 個 worker。在共用機器上，CPU 才是會影響別人的資源。
- **run 中斷後不能接續**，只能從頭重跑。
- `scripts/launch_sweep.py` 用 `start_new_session=True` 啟動子程序；送 SIGTERM 給 launcher 會把它的子程序一起關掉。
- 用 `setsid ... &` 啟動時，`$!` 拿到的是外層 wrapper 的 PID，不是 launcher 本身。
- **千萬不要 `pgrep -f "<pattern>" | xargs kill`**：pattern 會比對到執行這行指令的 shell 本身，結果把自己也殺掉。比對時要限定 `^.venv-jax/bin/python`，或先列出 PID，確認過再 kill。
- 一定要設 `XLA_PYTHON_CLIENT_MEM_FRACTION`。不設的話 JAX 每個 run 會吃到 5–9 GB，MuJoCo 的 EGL rendering 會 segfault。
