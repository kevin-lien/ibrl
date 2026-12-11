# Square（state）Q filter ablation：Q 值篩選 vs 隨機選老師

- 問題：IBRL 的 Q filter（用 critic 決定執行「老師 BC 動作」還是「學生 RL 動作」）真的有作用嗎？
- 前一份報告：[square_state_report.md](square_state_report.md)。該報告量到 IBRL soft Q filter 選老師的比例約 0.48，而且從 30k 步之後幾乎不變。
- 產生方式：`.venv-jax/bin/python tools/analysis/square_state_report.py ablation reports/figs`

## 1. 實驗設計

只改「怎麼在兩個候選動作中選一個」。其他設定全部和 IBRL 主實驗相同：

- 同一個 BC 老師（`exps/reproduce/square_state/prereq/bc_state/best.msgpack`，成功率 0.50）
- actor：3×1024，dropout 0.5
- critic：5-head RED-Q，取隨機 2 個 head 的 min
- UTD 2.5
- 500k steps，seeds 1/2/3

| 方法 | acting 時怎麼選 | TD bootstrap 時怎麼選 | 實際量到選 BC 的比例 |
|---|---|---|---|
| IBRL（soft Q filter） | softmax(10·[Q_RL, Q_BC]) | 同左 | 0.484 / 0.479 |
| `ibrl_rand50` | 每個 sample 以 p=0.5 隨機選 BC，與 Q 無關 | 同左 | 0.50 / 0.50 |
| `ibrl_rand_matched` | p=0.484（與 IBRL 比例對齊） | 同左 | 0.49 / 0.484 |

matched 組的作用：兩組「選老師的總比例」完全相同，差別只在「依 Q 值選」還是「擲硬幣選」。

## 2. 結果

![Q filter vs 隨機選擇](figs/qfilter_ablation_curves.png)

- 圖 (a)：基準方法（RLPD、RFT）、IBRL 與隨機 50% 版本放在一起比較。
- 圖 (b)：只比較 Q filter 和兩種隨機選擇。
- 曲線是 3 個 seed 的 mean ± sample SD。每個 seed 先取最近 3 次 eval 的 trailing 平均；表格用原始 eval 值。
- IBRL 和兩個隨機版本評估時，老師/學生的選擇機制仍然開著，老師也可能出手。RLPD 和 RFT 評估的只有 learner。
- 各方法的完整設定、UTD 與 SPS，見[第一份報告第 5 節](square_state_report.md#5-各方法的詳細設定utd-與執行速度)。

| 方法 | 100k | 200k | 300k | 400k | 500k | AUC（所有 eval 的平均成功率） | 500k 相對 IBRL 的下降 |
|---|---|---|---|---|---|---|---|
| IBRL（Q filter） | 0.60 ± 0.11 | 0.94 ± 0.03 | 0.96 ± 0.02 | 0.97 ± 0.03 | 0.97 ± 0.01 | 0.790 ± 0.014 | — |
| 隨機 50% | 0.66 ± 0.12 | 0.95 ± 0.03 | 0.93 ± 0.06 | 0.95 ± 0.01 | 0.97 ± 0.01 | **0.820 ± 0.008** | 0.00 |
| 隨機 matched（48.4%） | **0.75 ± 0.04** | 0.95 ± 0.03 | 0.93 ± 0.06 | 0.94 ± 0.00 | 0.95 ± 0.04 | **0.817 ± 0.020** | 0.03 |
| RLPD（參考） | 0.01 ± 0.01 | 0.03 ± 0.02 | 0.32 ± 0.07 | 0.73 ± 0.15 | 0.86 ± 0.09 | 0.330 ± 0.045 | 0.11 |
| RFT（參考） | 0.01 ± 0.01 | 0.05 ± 0.01 | 0.10 ± 0.09 | 0.20 ± 0.13 | 0.27 ± 0.20 | 0.103 ± 0.062 | 0.70 |

學習速度：第一次達到某個成功率所需的步數（3 seeds）

| 方法 | 第一次 ≥ 0.8 | 第一次 ≥ 0.9 | 最後 5 次 eval 平均 |
|---|---|---|---|
| IBRL（Q filter） | 130k / 130k / 170k（平均 143k） | 平均 147k | 0.959 ± 0.005 |
| 隨機 50% | 110k / 120k / 130k（平均 120k） | 平均 140k | 0.969 ± 0.016 |
| 隨機 matched | 90k / 90k / 110k（平均 97k） | 平均 127k | 0.957 ± 0.009 |
| RLPD | 平均 403k | 平均 433k | 0.879 ± 0.025 |

統計檢定：把兩個隨機組合在一起（n=6），和 IBRL（n=3）比較 AUC。

- AUC：0.818 ± 0.014 vs 0.790 ± 0.014（sample SD）
- Welch t 檢定 p ≈ 0.04，方向是**隨機版本比較好**
- 樣本數很小，這個 p 值只能當作參考

## 3. 結論

**在 Square（state）上，把 Q filter 換成擲硬幣，performance 完全沒有下降。早期學習甚至略快一點。**

1. **最終表現相同。** 500k 和最後 5 次 eval，三組都在 0.95–0.97，差距在 seed 雜訊範圍內。
2. **學習速度沒有變慢，反而略快。** 隨機版本達到 0.8 的步數平均早 20–45k 步，AUC 也高約 0.03。
3. **IBRL 相對 RLPD 的巨大優勢仍然存在。** 隨機版本和 IBRL 一樣，約 130k 步就到 0.9；RLPD 要約 430k 步。所以這個優勢來自「**一半的時間由老師的動作來探索，並且 TD target 有一半用老師的動作 bootstrap**」，而不是來自 Q 值的篩選。
4. **和前一份報告的觀察一致。** soft Q filter 的平均選擇比例本來就穩定在 0.48。現在進一步確認：它在個別 state 的選擇也沒有帶來比隨機更好的效果。換句話說，在這個設定下，Q filter 的行為等同於隨機選擇。

### 可能的原因

- β=10 時，Q_RL 和 Q_BC 的差距（成功獎勵 0/1，Q 約 0.5）通常小到 softmax 幾乎是 50/50，Q filter 本身就很「軟」。
- Q filter 可能造成一點負面效果：critic 在早期高估 RL 動作的 Q 值，使得 Q filter 在最需要老師的時候少選了老師。這可以解釋為什麼 matched 組在 100k 時（0.75）比 IBRL（0.60）好。不過這只是推測，沒有直接驗證。

### 限制

- 每組只有 3 seeds，只測了一個任務（Square state）。
- 評估時老師仍可能出手，所以這裡的成功率是「learner + 老師」組合策略的成功率，不是 learner 單獨的能力。
- 只測了 **soft** Q filter（`ibrl_soft`，也就是 repo 給 Square state 的設定）。hard argmax 版本（`ibrl`）沒有測。
- acting 和 bootstrap 兩處同時換成隨機，所以無法分開看這兩處各自的貢獻。
- IBRL 主實驗是 10 個 run 同時跑，ablation 是 6 個同時跑。這只影響 wall-clock，不影響每一步的演算法行為。

### 可以接著做的實驗（尚未執行）

| 實驗 | 要回答的問題 |
|---|---|
| p=0：只用 RL actor，但保留相同網路與 BC 老師的 checkpoint | 老師的動作到底需不需要？ |
| 只在 acting 時隨機，bootstrap 保留 Q filter（或反過來） | 收益來自探索還是 bootstrap？ |
| hard Q filter（`ibrl`）vs 隨機 | hard 版本是否不同？ |
| 換成 Can / pixel Square | 結論能否推廣到其他任務？ |

## 4. 檔案

- 設定：`scripts/sweeps/square_state_qfilter.yaml`（`act_method: ibrl_random`，`random_bc_prob`）
- 演算法：`jax_ibrl/state_agent.py` 的 `_select`，method `ibrl_random`
- 實驗輸出：`exps/reproduce/square_state_qfilter/{ibrl_rand50,ibrl_rand_matched}/seed{1,2,3}/`
- 數值摘要：`reports/figs/summary_ablation.json`
