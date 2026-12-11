# Square（state）重現報告：IBRL vs RLPD vs RFT

- 任務：Robomimic NutAssemblySquare，低維 state（23 維 × frame stack 3 = 69 維）
- 程式：本 repo 的 JAX port（`train_rl_jax.py`）。對 torch 原版的數值 parity 測試已通過（相對誤差 ≤ 5e-7）
- 設定：`scripts/sweeps/square_state.yaml`，每個方法 3 seeds（1, 2, 3），各 500k env steps
- 評估：每 10k steps 評估 50 個 episode；數值都是 3 個 seed 的 mean ± sample SD（ddof=1）。圖上每個 seed 先取最近 3 次 eval 的 trailing 平均，表格則用原始 eval 值
- 產生方式：`.venv-jax/bin/python tools/analysis/square_state_report.py main reports/figs`

## 1. 學習曲線

![Square state 學習曲線](figs/square_state_curves.png)

星號是論文 Fig. 4（Square state）在 300k 的值，從圖上目測讀出，大約有 ±0.03 的讀圖誤差。論文的 x 軸只到 300k，我們多跑到 500k。

**評估方式：** IBRL 評估時 Q filter 仍然開著，所以老師也可能出手，和 IBRL 論文的做法相同。RLPD 和 RFT 評估的只有 learner 本身。

## 2. 數值比較

| 方法 | 100k | 200k | 300k（論文） | 400k | 500k | 最後 5 次 eval 平均 |
|---|---|---|---|---|---|---|
| IBRL | 0.60 ± 0.11 | 0.94 ± 0.03 | **0.96 ± 0.02**（0.95） | 0.97 ± 0.03 | 0.97 ± 0.01 | 0.96 ± 0.01 |
| RLPD | 0.01 ± 0.01 | 0.03 ± 0.02 | **0.32 ± 0.07**（0.27） | 0.73 ± 0.15 | 0.86 ± 0.09 | 0.88 ± 0.03 |
| RFT | 0.01 ± 0.01 | 0.05 ± 0.01 | **0.10 ± 0.09**（0.04） | 0.20 ± 0.13 | 0.27 ± 0.20 | 0.30 ± 0.15 |
| BC（老師） | 最後一個 epoch 評估 100 episodes = **0.50**；最佳 epoch = 0.54 | | （≈ 0.57） | | | |

各 seed 最後一次 eval 與執行時間：

| 方法 | seed1 | seed2 | seed3 | wall-clock（每個 run，10 個 run 同時跑在 2 張 GPU 上） |
|---|---|---|---|---|
| IBRL | 0.98 | 0.96 | 0.98 | 4.8–5.2 h |
| RLPD | 0.92 | 0.76 | 0.90 | 4.7 h |
| RFT | 0.50 | 0.16 | 0.16 | 5.3 h |

### 和論文像不像？

**像。** 在 300k，三個方法的數值都落在論文值附近：IBRL 0.96 vs 0.95；RLPD 0.32 vs 0.27；RFT 0.10 vs 0.04。排序也和論文一樣：IBRL ≫ RLPD > RFT。

- IBRL 約 200k 就收斂到約 0.95，之後很穩定（3 個 seed 的 SD ≤ 0.03），比老師（0.50）高很多。
- RLPD 在 300k 之後才開始快速上升，500k 時到 0.86。論文的圖停在 300k，所以看不到這段。延長到 500k 後，RLPD 和 IBRL 的差距縮小了，但 sample efficiency 的差距（約 100k vs 約 450k 才到 0.9）依然很明顯。
- RFT 進步最慢，seed 間差異也最大（0.16 到 0.50）。
- 我們的 BC 比論文略低（0.50 vs 約 0.57），但 IBRL 最終表現不受影響。

## 3. Q filter 到底選了誰？

![IBRL soft Q filter 選擇老師動作的比例](figs/ibrl_qfilter_bc_ratio.png)

IBRL 用的是 `ibrl_soft`：

```
P(選 BC) = softmax(β · [Q(s, a_RL), Q(s, a_BC)])[1],  β = 10
```

這個 Q 值取自 5 個 critic head 中隨機 2 個的 min，用在兩個地方：

- **acting**：與環境互動時選哪個動作執行
- **TD bootstrap**：算 target 時選哪個 next action

量測結果（3 seeds，整個 500k 的平均）：

| | 選 BC 的比例 |
|---|---|
| acting | **0.484** |
| TD bootstrap | **0.479** |

從約 30k steps 開始，這個比例就幾乎固定在 0.48，一路維持到 500k。

**解讀：** 平均比例接近 50/50，表示 Q(s, a_RL) 和 Q(s, a_BC) 平均差距很小。β = 10 時，Q 差 0.05 才會變成 62/38，差 0.1 才會變成 73/27。所以就「平均比例」來看，soft Q filter 的行為接近擲硬幣，這也是懷疑 Q filter 沒有作用的合理依據。

但平均接近 0.5 不代表每個 state 都是隨機的。Q filter 仍可能在少數關鍵 state（Q 差距大的地方）做出正確選擇，而這種效果從平均比例上看不出來。要分辨這兩種可能，需要下面的 ablation。

## 4. 接下來：Q filter ablation（已自動啟動）

把 IBRL 的 Q filter 換成**與 Q 無關的隨機選擇**，其他設定完全不變：actor、critic、BC 老師（同一個 `best.msgpack`）、UTD、dropout、500k steps。acting 和 TD bootstrap 兩處都替換。

| 新方法 | 規則 | 目的 |
|---|---|---|
| `ibrl_rand50` | 每個 sample 以 p = 0.5 選 BC，否則選 RL | 使用者指定的 50/50 |
| `ibrl_rand_matched` | p = **0.484**（= 上面量到的 IBRL acting 比例） | 選老師的比例與 IBRL 完全相同，只差在「依 Q 選」vs「隨機選」 |

- 設定檔：`scripts/sweeps/square_state_qfilter.yaml`
- 輸出：`exps/reproduce/square_state_qfilter/`
- 主實驗結束後由 `scripts/chain_qfilter_ablation.sh` 自動啟動，6 個 run 全部同時跑（每張 GPU 3 個）

0.484 和 0.5 非常接近，所以這兩組幾乎是同一個條件。結果出來後，若兩者沒有差異，可以視為 6 個 seed 一起看。

**判讀方式：**

- 若隨機版本的曲線和 IBRL 重疊，代表在 Square 上 IBRL 的優勢主要來自「有一半的時間由老師帶著探索、bootstrap 也有一半用老師的動作」，而不是 Q 值的篩選。
- 若隨機版本明顯變慢或變差，代表 Q filter 在少數關鍵 state 的選擇確實重要。

結果會寫在第二份報告 `reports/square_state_qfilter_report.md`。

## 5. 各方法的詳細設定、UTD 與執行速度

### 共用設定（三個方法完全相同）

| 項目 | 值 |
|---|---|
| 環境 | robosuite 1.4.1 NutAssemblySquare，Panda，OSC_POSE；episode 長度上限 300，成功即結束；sparse reward 0/1 |
| 觀測 | state 23 維 × stack 3 = 69 維（eef_pos、eef_quat、gripper_qpos、object） |
| 示範資料 | 50 條人類示範（全部成功），一開始放進 online replay。online replay 是 FIFO，跑到約 950 個 online episode 後示範會被擠出。RLPD 和 RFT 另外有一份**獨立、不會被擠出**的示範 buffer |
| 預熱 | 50 個 episode 後才開始訓練 |
| Replay | 1000 episodes（FIFO），3-step return，γ = 0.99，batch 256 |
| 演算法骨架 | TD3：固定探索噪音 σ = 0.1，target policy noise clip 0.3 |
| Critic | RED-Q 5 個 head（3×1024，LayerNorm）。target 與 Q filter 用隨機 2 個 head 的 min；actor loss 用 5 個 head 的 min |
| Optimizer | Adam，lr 1e-4（actor、critic 相同），target τ = 0.01 |
| 更新頻率 | 每 2 個 env step 做一輪更新：critic 5 步 + actor 1 步 |
| **UTD** | **critic 2.5**（5 / 2），**actor 0.5**（1 / 2），三個方法相同 |
| 評估 | 每 10k steps 跑 50 episodes（5 個 CPU worker），actor 不加噪音 |
| 訓練長度 | 500k env steps，seeds 1/2/3 |

### 各方法不同之處

| 方法 | 每個 batch 的資料 | Actor | 額外機制 |
|---|---|---|---|
| **BC 老師** | 只用 50 條示範 | MLP 3×1024，dropout 0.5 | 200k gradient steps，lr 1e-4，grad clip 100；取 eval 最好的 checkpoint（0.54），最終 100-episode eval 0.50 |
| **IBRL** | 256 全部來自 online replay。示範只在開始時放入，不另外 oversample，之後會被擠出 | MLP 3×1024，**dropout 0.5** | soft Q filter，β = 10。acting 和 TD bootstrap 都在 a_RL 與 a_BC 之間依 softmax(β·Q) 抽樣；老師凍結不訓練 |
| **RLPD** | **128 online + 128 示範**（對稱抽樣，示範 buffer 永久保留） | MLP 3×1024，dropout 0 | 無老師 |
| **RFT** | 256 來自 online replay；BC loss 另外從示範 buffer 抽 256 | MLP 3×1024，dropout 0 | 先在同一個 run 裡用 BC 預訓練 actor 50k 步，再做 RL；RL 期間加 BC loss（係數 0.1，dynamic ratio） |
| **隨機 50% / 48.4%**（ablation） | 同 IBRL | 同 IBRL（dropout 0.5） | 不看 Q 值，以機率 p 選老師動作。acting、TD bootstrap 和評估三處都換掉 |

### 執行速度（SPS = env steps / 秒）

| 方法 | 每個 run 的整體 SPS（含 eval） | 純訓練區段 SPS（不含 eval） | 每個 run 的 wall-clock | 當時同時跑幾個 run |
|---|---|---|---|---|
| IBRL | 27.6 | 32.0 | 5.0 h | 10 個（9 個 RL + 1 個 BC，共用 2 GPU / 20 CPU 核心） |
| RLPD | 29.4 | 36.8 | 4.7 h | 同上 |
| RFT | 26.3 | 34.3 | 5.3 h（含 50k 步 BC 預訓練） | 同上 |
| 隨機 50% | 35.1 | 41.5 | 3.95 h | 6 個 |
| 隨機 48.4% | 35.3 | 41.4 | 3.93 h | 同上 |

- 9 個 run 同時跑時，總吞吐量約 250 env steps/s；ablation 6 個同時跑時約 210 steps/s。
- 時間分配（每 10k steps，IBRL 主實驗）：env 124 s、act 36 s、train 84 s、eval 42 s。
- 瓶頸是 CPU 上的 MuJoCo 模擬。單獨一個 run 時 env 每步 7 ms；多個 run 搶 CPU 時變成每步約 12 ms。
- ablation 跑得比較快，只是因為同時跑的 run 比較少（6 vs 10），演算法本身的速度沒有差別。
