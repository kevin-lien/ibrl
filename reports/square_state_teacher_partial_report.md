# Square（state）強老師：hard / soft Q filter vs 隨機 50%（中途停止的初步結果）

- 狀態：GPU 要讓給別人使用，6 個 run 在約 **330k–363k / 500k 步時手動停止**，只有 **2 個 seed**。以下是初步結果，不是最終結論。
- 設定：`scripts/sweeps/square_state_teacher_strong.yaml`。老師是主實驗的 BC（成功率 0.50）；其他設定和 IBRL 主實驗相同（UTD 2.5，actor dropout 0.5）。
- 新增的 learner-only 評估：每次 eval 會在同樣 50 個初始狀態上再跑一次「RL actor 單獨、老師完全不出手」的評估。
- 產生方式（只用 CPU）：`CUDA_VISIBLE_DEVICES="" .venv-jax/bin/python tools/analysis/square_state_report.py teacher reports/figs`

![強老師初步結果](figs/teacher_strong_partial.png)

## 數值

所有 run 都有資料的範圍只到 330k，所以統一取 330k 以前的最後 5 次 eval 平均（mean ± sample SD，n=2）：

| 方法 | 帶老師評估 | learner 單獨 | 差距 | 100k（帶老師 / learner） | 200k | 300k | 老師實際執行比例 |
|---|---|---|---|---|---|---|---|
| hard Q filter | 0.84 ± 0.02 | 0.69 ± 0.05 | +0.16 | 0.31 / 0.04 | 0.82 / 0.43 | 0.85 / 0.71 | 0.508 |
| soft Q filter（β=10） | 0.93 ± 0.01 | 0.84 ± 0.06 | +0.09 | 0.71 / 0.39 | 0.92 / 0.83 | 0.93 / 0.78 | 0.481 |
| 隨機 50% | **0.95 ± 0.00** | **0.87 ± 0.01** | +0.08 | 0.67 / 0.30 | 0.97 / 0.74 | 0.95 / 0.89 | 0.500 |

## 初步觀察

1. **hard Q filter 明顯最差。** 不論用哪種評估方式，它都學得比較慢，最後也比較低：learner 單獨 0.69，另外兩個方法約 0.84–0.87。
   - 它執行老師動作的比例（約 0.5，中段一度到 0.58）和隨機 50% 差不多。所以差別不在用了多少老師，而在「用 Q 值硬選」這件事本身。
   - 這和外部 StackCube 實驗「hard Q filter 比相同比例的隨機差」一致。
2. **soft Q filter 和隨機 50% 打平**，兩種評估方式都一樣，和之前 3 seeds 的 ablation 結論相同。
3. **learner 單獨的成績比帶老師評估低 0.08–0.16。** 也就是說，評估時讓老師出手確實會把分數墊高。hard 版的差距最大（0.16），表示它的 learner 最依賴老師。
4. 隨機 50% 的 learner 單獨成績（0.87）不輸 soft Q filter（0.84），所以「隨機選擇只是靠老師撐分數」的疑慮不成立。

## 限制與尚未完成的部分

- 只有 2 個 seed，也沒跑完 500k。不過 hard 和另外兩個方法的差距，大於 seed 之間的差異。
- 弱老師的 BC 已經訓練好（`exps/reproduce/square_state_teacher/weak/prereq/bc_weak10/`，100 個 episode 成功率 0.13），但用它的 RL 實驗還沒跑。
- 這些 run 沒辦法從中途接續，之後要完成的話必須從頭重跑。
