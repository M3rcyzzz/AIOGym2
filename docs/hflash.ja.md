# Hflash：GPU バッチ並列プロセス制御シミュレータおよび評価プラットフォーム

[English](hflash.md) | [简体中文](hflash.zh-CN.md) | **日本語**

`hflash` は、多変数産業プロセス制御、強化学習（RL）、オンライン DAgger、オンラインシステム同定、モデル予測制御（MPC）研究向けの **GPU バッチ並列・純 `torch.no_grad()` 高速フォワード** シミュレーションおよびベンチマーク基盤です（独立リポジトリ：[`M3rcyzzz/Hflash`](https://github.com/M3rcyzzz/Hflash)）。

特定のニューラルネットワーク構造や学習フレームワークに一切依存せず、すべての物理ステップを `torch.no_grad()` 下で計算グラフを構築せずに実行します。ブラックボックス RL/DAgger の高速ロールアウト、PID/MPC ベースライン比較、産業プロセス制御ベンチマークとしてそのまま利用できます。

---

## 1. 2 階層の環境 API とゼロオーバーヘッド関数カーネル（10 行で開始）

`hflash` は用途に応じた 2 つの環境ラッパーと純関数カーネルを提供し、すべて同一の物理エンジンと数理仕様を共有します。

### 1.1 単一プラント環境：`hflash.make(...)`

対話的デバッグ、単一装置検証、標準的な Gymnasium 互換 RL ループに適しています。デフォルトでは**実際の物理工学単位**（K、kPa、cm、mol/s、pH など）を返し、`units="normalized"` で無次元正規化座標へ切り替えられます。

```python
import numpy as np
import hflash

env = hflash.make("FCCU-v1", units="physical", seed=42)
obs, info = env.reset()
for _ in range(20):
    action = np.zeros(env.nmv, dtype=np.float32)  # 1 ステップ変化率上限に対する操作量増分 [-1, 1]
    obs, reward, terminated, truncated, step_info = env.step(action)
    if terminated or truncated:
        break
```

### 1.2 GPU バッチ並列ベクトル環境：`hflash.make_vec(...)`

大規模並列ロールアウトや非対称アクター・クリティック強化学習向けです。`tensors=True` でゼロコピーの GPU/CPU PyTorch テンソルを直接返し、`env.physics_state()` で学習時クリティック専用の特権物理真値スナップショットを、`env.resume_next_window()` で複数ウィンドウ間の連続引き継ぎ（own-stay）を利用できます。

```python
import torch
import hflash

env = hflash.make_vec("nodiff_curriculum", num_envs=32, seed=0, device="cpu", tensors=True)
obs, _ = env.reset()
for _ in range(16):
    action = torch.zeros(32, env.nmv)
    obs, reward, terminated, truncated, info = env.step(action)
priv = env.physics_state()              # 特権物理真値（delay_buffer・真の状態ベクトル）
obs_w1, win_info = env.resume_next_window()
```

### 1.3 純関数カーネル：`hflash.build` / `reset` / `observe` / `step`

最高スループットの並列サンプリング、反事実ロールアウト（`hflash.step_pure`）、カスタム学習パイプライン向けです。

```python
import torch
import hflash

batch = hflash.build(32, seed=0, dims="12x5", mixture="nodiff_curriculum")
st = hflash.reset(batch)
for k in range(32):
    obs = hflash.observe(batch, st, k, units="normalized")
    st, out = hflash.step(batch, st, torch.zeros(32, batch.nmv), k)
```

---

## 2. シナリオ分類：学習（メカニスティック／生成）と評価

`hflash` のすべてのシナリオは **2 区分のみ** に統一されています：

1. **学習（Training）**（登録計 48 種）：
   - **メカニスティックシナリオ（34 族）**：第一原理 ODE/DAE プラント（`hflash.list_plants(split="train")`）。
   - **生成シナリオ（14 種）**：実プラントの難所を網羅する手続き型 MIMO ジェネレータ（`hflash.plants.prior`）。
2. **評価（Evaluation）**（20 族メカニスティック ＋ 凍結評価トラック）：
   - **評価用メカニスティックシナリオ（20 族）** は `hflash.list_plants(split="eval")` で列挙できます（MIT 14 族、出典帰属 6 族）。学習やモデル選択での使用歴は個々の実験記録で確認してください。
   - **凍結評価スイート**：多規模 MIMO・恒久ドリフト・複合故障・無ペア盲制御・多周期カスケード（`AIOGym Bench`）。

### 2.1 学習 · 生成シナリオ（14 種）と配合プリセット

`hflash.plants.prior` は **14 種の生成シナリオ**（`hflash.FAMILY_MAP_VERSION == "v1"`）を定義し、`check_operating_point` と `check_ramp_path` で運転点とランプ経路を確認します。

| シナリオ名 | 対象とする実プロセスの課題 |
|---|---|
| `standard_v2` | 汎用 MIMO 基準：質量保存タンク連鎖（`STOCK`）、自由度整合積分ゾーン、許容帯域とスパンの分離、CV/MV スロット順列置換 |
| `boundary_park` | 0% / 100% バルブ境界パーキング、片側ゾーン制約、経済プッシュ、1 ウィンドウあたり 2 回以上の境界↔稼働切替 |
| `strong_nonlinear` | 3 種の強非線形出力：高純度蒸留の非対称指数（3.3–24.5×）、非単調ゲイン反転（`gain_sign=0`）、急峻な pH 滴定シグモイド（10–40×） |
| `long_delay_rhp` | 層化長大無駄時間（28–64 ステップ）、高ゲイン積分系、強い右半平面（RHP）逆応答、負荷依存の可変遅延 |
| `grade_transition` | 15–45 バンド規模の到達可能銘柄切替ランプと 3–5 倍のゲイン・時定数ドリフト同期変化（全経路実行可能性検証済） |
| `turndown` | 低負荷ターンダウン（バルブ開度 6%–25%）、無駄時間・遅れの 2–2.8 倍延伸、低開度弁座スティクション増幅 |
| `periodic_disturbance` | 3 次高調波の日周・プロセス振動＋滑らかな周期パルス＋低速 OU ドリフト（ウィンドウ間位相連続） |
| `multi_fault_stress` | 宣言的同時複合故障 `FaultSpec`（最大 3 スロット同時）：不良品質、無警告フリーズ、緩慢ドリフト、弁固着、速度劣化、間欠欠損 |
| `step_load_shock` | 予告なしの大型不可測ステップ負荷外乱（4–12 バンド、45% で同符号 2 段衝撃、70–240 ステップ長期維持）。定常偏差・積分不足を集中検証 |
| `ill_conditioned_rga` | 高 RGA の強結合系と悪条件ゲイン行列 |
| `split_range_cascade` | スプリットレンジ弁、内側ループの遅れと静止摩擦 |
| `async_lab_fouling` | 非同期分析計のサンプル保持、ドリフトと欠測 |
| `safety_trip_unstable` | 弱い不安定モードと厳しいゾーン制約 |
| `constraint_conflict_cascade` | 内側ループ供給制限（`CapSpec`）と回復下でのハード制約・追従競合 |

### 学習生成シナリオ配合（`hflash.MIXTURES`）と 7 軸診断スライス

- `core_anchor`：汎用 MIMO と長大無駄時間を中心とした導入配合（同時故障なし）。
- `full_curriculum`：最初の 8 種を均等にカバーする標準配合。
- `hard_frontier`：強非線形・境界パーキング・長大無駄時間逆応答の比率を高めた高難度配合。
- `stress_ftc`：低負荷・周期外乱・複合故障を重点強化した耐故障制御配合。
- `nodiff_curriculum`：9 種を網羅し `step_load_shock` と高難度領域を強化した、ブラックボックス Online DAgger・RL 向け配合。
- `stage13_h5` は同じ 9 種のうち標準 MIMO・故障・負荷外乱を重点的に抽出します。
- `universal_v3` は 14 種のうち 13 種に正の重みを割り当てます（`constraint_conflict_cascade` は除外）。

`hflash.build_val_slices_v2(seed=2_000_000)` により、長大無駄時間・境界パーキング・ゲイン反転・保存液位連鎖・周期外乱・銘柄切替・ブラインド無ペア制御の 7 軸診断スライスを一括構築できます。

---

## 3. メカニスティックシナリオ一覧（学習 34 族 · 評価 20 族）

全 54 族の ODE/DAE プラントは統一されたシンボリック式エンジンでコンパイルされ、解析ヤコビアンと GPU バッチ陰解法ステップに対応します（最新カタログは `hflash.catalog_snapshot()` を参照）。`hflash.list_plants(split="train")` / `hflash.list_plants(split="eval")` で学習・評価別に取得でき、`include_contrib=False` で MIT ライセンスのみに限定できます。

### 3.1 学習 · メカニスティックシナリオ（34 族・MIT ライセンス）

| キー | エイリアス | 分野 | `nx / nmv / ncv` | 主な動特性・難所 |
|---|---|---|---:|---|
| `qtank` | `QTank-v1` | 水力・液位 | 4 / 2 / 4 | Johansson 4 タンク系、MIMO 干渉、右半平面零点 |
| `ph` | `PH-v1` | 酸塩基中和 | 4 / 2 / 2 | 電荷収支 DAE、急峻な S 字滴定非線形性 |
| `vdv` | `VDV-v1` | 化学反応器 | 4 / 2 / 4 | Van de Vusse 反応器、逆応答、ゲイン反転 |
| `excstr` | `ExCSTR-v1` | 化学反応器 | 4 / 2 / 4 | 発熱 CSTR、熱暴走リスク、安全トリップインターロック |
| `bio` | `Bioreactor-v1` | バイオプロセス | 3 / 2 / 3 | Haldane 基質阻害非線形動特性、長時定数 |
| `evap` | `Evaporator-v1` | 分離プロセス | 3 / 3 / 4 | Newell–Lee 蒸発缶、積分液位、MIMO 干渉 |
| `furnace` | `Furnace-v1` | 加熱炉 | 10 / 3 / 5 | 多パス加熱炉の温度バランス、高速熱応答 |
| `gasnet` | `GasNet-v1` | ガス管網 | 3 / 2 / 3 | 圧縮性ガス配管網の圧力・流量連成 |
| `hex` | `HEXNet-v1` | 熱交換網 | 18 / 2 / 3 | 対向流熱交換器ネットワーク、バイパス制御と輸送遅れ |
| `column` | `ColumnA-v1` | 石油化学 | 82 / 2 / 4 | Skogestad 蒸留塔 A、高 RGA 悪条件、高純度非線形性 |
| `bldg` | `Building-v1` | 建築空調 | 13 / 3 / 5 | 多ゾーン熱容量、多時間スケール快適性制御 |
| `comp` | `Compressor-v1` | ターボ機械 | 4 / 2 / 4 | 遠心圧縮機サージ境界、ゲイン反転、安全トリップ |
| `rsr` | `RSR-v1` | 化学プラント | 46 / 3 / 5 | 反応・分離・リサイクル循環、積分ホールドアップ |
| `amm` | `Ammonia-v1` | 化学反応器 | 60 / 3 / 7 | 多段クエンチ自熱アンモニア合成塔、熱帰還・安全トリップ |
| `heater` | `FiredHeater-v1` | 製油所加熱炉 | 70 / 4 / 9 | 分布熱容量 4-MV 原油加熱炉、パスバランス |
| `multidelay_col` | `MultiDelayCol-v1` | 石油化学 | 67 / 3 / 4 | 3×3 Ogunnaike–Ray 蒸留塔、5–47 ステップ不等長可変無駄時間 |
| `heat_rxn` | `HeatRxn-v1` | 化学反応器 | 10 / 3 / 5 | 原料–流出物熱交換統合 CSTR、正の熱フィードバックとゲイン反転 |
| `interacting_tanks` | `InteractingTanks-v1` | 水力・液位 | 5 / 4 / 6 | 直並列 4 タンクポンプ網、ポンプ特性曲線・ヘッダ圧降下・質量保存 |
| `plantwide_rxn_col` | `PlantwideRxnCol-v1` | 化学プラント | 14 / 8 / 12 | 発熱反応器・フラッシュ分離・ガス循環・蒸留塔 |
| `semicon_rtp` | `SemiconRTP-v1` | 半導体 | 10 / 6 / 8 | ウェハ急速熱処理、放射伝熱、温度差トリップ |
| `hrsg_steam_net` | `HRSGSteamNet-v1` | 蒸気動力 | 10 / 5 / 8 | 二圧式排熱回収ボイラ、逆応答、減温スプレー |
| `cryo_heatpump` | `CryoHeatPump-v1` | 冷凍 | 8 / 4 / 7 | 低温ブラインヒートポンプ、過熱度と液戻り |
| `petlyuk_dwcol` | `PetlyukDWC-v1` | 分離 | 12 / 5 / 8 | 三成分 Petlyuk 分割壁蒸留塔、熱結合と高純度領域 |
| `polymer_extruder` | `PolymerExtruder-v1` | 高分子 | 8 / 4 / 7 | 二軸反応押出機、せん断発熱とダイ圧力 |
| `rotary_kiln` | `RotaryKiln-v1` | 熱処理 | 10 / 4 / 7 | 向流式回転窯、回転速度に依存する移流遅れと放射伝熱 |
| `microgrid_bess_hx` | `MicrogridBESS-v1` | エネルギー | 9 / 5 / 8 | 蓄電池と熱電併給、周波数応答と充電状態の積分特性 |

### 3.2 評価 · メカニスティックシナリオ（20 族）

| キー | エイリアス | 分野 | `nx / nmv / ncv` | ライセンス | 主な動特性・難所 |
|---|---|---|---:|---|---|
| `bsm1` | `BSM1-v1` | 下水処理 | 145 / 4 / 7 | MIT | IWA ASM1 生物脱窒プロセス、多時間スケール循環 |
| `btcol` | `BTColumn-v1` | 石油化学 | 67 / 3 / 16 | MIT | 20 段ベンゼン–トルエン蒸留塔・安全トリップ |
| `meoh` | `MethanolCol-v1` | 石油化学 | 61 / 3 / 16 | MIT | 18 段非理想 NRTL メタノール–水蒸留塔・安全トリップ |
| `debut` | `Debutanizer-v1` | 石油精製 | 193 / 3 / 16 | MIT | 30 段多成分デブタナイザー塔・安全トリップ |
| `boiler` | `Boiler-v1` | 発電ボイラ | 3 / 3 / 4 | MIT | 160 MW Åström–Bell ドラムボイラ、シュリンク＆スウェル |
| `wo` | `WilliamsOtto-v1` | 化学反応器 | 10 / 3 / 5 | MIT | Williams–Otto 反応・デカンタ・循環プラント |
| `mma` | `MMAReactor-v1` | 重合反応 | 5 / 2 / 4 | MIT | 発熱 MMA 重合釜、ゲル効果・銘柄感度 |
| `cryst` | `Crystallizer-v1` | 晶析分離 | 6 / 2 / 4 | MIT | 冷却晶析装置・粒子群収支、低速非線形 |
| `boiler2` | `DrumBoiler-v1` | 発電ボイラ | 4 / 3 / 4 | MIT | 4 状態ドラムボイラ、偽水位逆応答と安全トリップ |
| `fccu` | `FCCU-v1` | 石油精製 | 8 / 3 / 7 | MIT | 流動接触分解装置：反応–再生熱循環、CO アフターバーン・差圧トリップ |
| `fedbatch_bio` | `FedBatchBio-v1` | バイオプロセス | 7 / 3 / 6 | MIT | 流加培養リアクタ：時変液量・時変ゲイン・溶存酸素連成 |
| `dc_chiller` | `DCChiller-v1` | データセンタ冷却 | 6 / 3 / 6 | MIT | チップ直冷 CDU＋チラー、非線形 Gordon–Ng COP・自然冷却境界パーキング |
| `pem_elec` | `PEMElectrolyzer-v1` | クリーンエネルギー | 5 / 4 / 7 | MIT | 50 kW PEM 水電解スタック、高速圧力／低速熱慣性、膜差圧トリップ |
| `headbox` | `Headbox-v1` | 製紙工業 | 10 / 3 / 5 | MIT | 加圧ヘッドボックス、超高速空気クッション圧力＋21 ステップ輸送遅れ |
| `tep` | `TEP-v1` | 化学プラント | 60 / 4 / 17 | 帰属明記 | Tennessee Eastman Process（4-MV）全工場プロセス |
| `tep9` | `TEP9-v1` | 化学プラント | 60 / 9 / 17 | 帰属明記 | Tennessee Eastman Process（9-MV）拡張版 |
| `vam` | `VAM-v1` | 石油化学 | 312 / 6 / 22 | 帰属明記 | 酢酸ビニルモノマー全工場ガス循環プロセス |
| `gaslib` | `GasLib-v1` | ガス管網 | 186 / 4 / 9 | 帰属明記 | GasLib-24 圧縮性ガス輸送幹線ネットワーク |
| `refrig` | `Refrigeration-v1` | 冷凍サイクル | 4 / 2 / 5 | 帰属明記 | IFAC 2018 二相冷凍サイクル DAE |
| `badgwell` | `BadgwellHeater-v1` | 加熱炉 | 28 / 3 / 5 | 帰属明記 | Badgwell 多パス加熱炉ベンチマーク |

> **ライセンス注記**：帰属明記の評価プラント 6 族は `hflash/plants/contrib_suite/` に物理分離されており、出典表記は [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) に記載されています。MIT のみに限定する場合は `include_contrib=False` を指定できます。

---

## 4. 数値精度と情報隔離コントラクト

1. **純フォワード `torch.no_grad()` ＋ 低精度混在（`autocast`）禁止**：計算グラフを一切構築せず、カーネル内部を FP32/FP64 に強制することで BF16/FP16 による数値ドリフトや陰解法発散を防止します。
2. **剛性 ODE/DAE 陰解法と解析線形化**：コンパイル時のシンボリック式グラフから厳密なヤコビアン $(A, B, C, D)$ を解析生成し、**L-安定 2 段 Rosenbrock 法（ROS2）＋代数ニュートン射影** と 3 段階精度ガード（`adaptive` / `static_guarded` / `fixed`）で積分します。
3. **ステートレス決定論的乱数と反事実ステップ**：SplitMix64 により同一 `(batch, state, k)` での `step_pure` 呼び出しは入力状態を変更せずビット単位で完全一致します。
4. **物理ハード制約・インターロック・失敗上限ペナルティ**：バルブ開度/変化率制限・量子化・`FaultSpec` 故障を物理的に強制し、安全トリップ・数値発散・`NaN`/`Inf` 出力が発生した瞬間に `fail` をラッチして残りウィンドウ全ステップに `L_FAIL = 500.0` を課します（同一バッチ内の他エピソードへ波及しません）。
5. **厳密な情報隔離**：公開観測 `Obs` には計器から観測可能な信号のみを格納し、内部物理真値は学習クリティック専用の `hflash.physics_state(batch, state, k)` 経由でのみ提供します。

---

## 5. Hflash Studio（クロスプラットフォーム Web ワークベンチ）

`hflash.studio` は **Tier0 Design System** と **ISA-101 High-Performance HMI** に準拠したクロスプラットフォーム Web UI です。Python 標準ライブラリ（`ThreadingHTTPServer`）が事前ビルド済み静的フロントエンドを配信するため、**macOS / Windows / Linux で Node.js 不要・追加 Python 依存ゼロ**で即座に起動できます。

```bash
# ローカル起動して既定ブラウザを自動で開く
python -m hflash.studio
# またはインストール済みコンソールコマンド
hflash-studio --port 7860
# ヘッドレス Linux / SSH サーバ向け
python -m hflash.studio --host 0.0.0.0 --port 7860 --no-browser
```

3 つの統合ワークスペース（言語切替・物理／`±σ` 単位切替・`⌘K` クイックジャンプ対応）：
1. **Control Room（制御室）**：左から右へ閉ループを直感表現——左に **学習（34 メカニスティック／14 生成）・評価（20 メカニスティック）** ナビゲータ、中央に主要装置の動的 ISA-101 P&ID・全装置共通のゲイン／無駄時間信号フロー図・結合行列 `K`・特権 `PhysicsState` X-Ray 遅延パイプライン可視化と同期トレンド群、右にコントローラ切替・手動バルブスライダ・6 種 `FaultSpec` リアルタイム故障注入と目標値微調整、下部に再生／単ステップ／`Next Win` 継続バーを配置（`Space` / `→` / `←` / `R` 対応）。
2. **Arena（同条件比較アリーナ）**：同一シナリオ・同一シード・同一ノイズ・同一イベント上で複数コントローラを並列評価し、AIOGym Bench スコアカード、同期 P&ID リプレイ、マルチコントローラ比較曲線および厳密 RFC-8259 JSON 出力を提供。
3. **Scenes & Audit（シナリオ＆7 関門監査）**：ワンクリックで `hflash.conform()` の 7 項目ゼロリーク監査を実行し、学習／評価・MIT のみ・トリップ有無で絞り込んだ全 54 メカニスティック、14 生成シナリオ、7 配合比率を一覧・即起動できます。

フロントエンド開発ソースはリポジトリ直下の `studio/`（Vite + React + TypeScript + Tailwind v4）にあり、`cd studio && npm ci && npm run build` で `hflash/studio/static/` を再生成できます。

---

## 6. ベンチマーク仕様と上流自動同期

- **AIOGym Bench 評価仕様**：[docs/aiogym-bench.ja.md](aiogym-bench.ja.md)。
- **独立ミラー**：[`M3rcyzzz/Hflash`](https://github.com/M3rcyzzz/Hflash) は `M3rcyzzz/AIOGym2` から自動同期されます。

```bash
# 上流 AIOGym2 からバイト単位同期を検証
python scripts/sync_hflash.py --check

# 独立リポジトリのローカル出力および wheel ビルド
python scripts/export_hflash.py --out "$(mktemp -d)/Hflash" --build-wheel
```
