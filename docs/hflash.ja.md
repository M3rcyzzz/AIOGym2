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

## 2. 9 つの反温室プロセス事前分布とカリキュラム構成

従来の合成多変数ベンチマークは「温室」になりがちです。バルブは常に中開度に留まり、プラントはほぼ線形で無駄時間が短く、タンク連鎖の質量保存や複合故障も欠けています。

`hflash.plants.prior` は実プラントの難所を体系化した **9 種類のランダム学習シナリオ族** を提供します。すべての運転点は生成時に物理実行可能性リジェクションサンプリング（`check_operating_point` / `check_ramp_path`）で検証され、事後的なサンプル除外は一切行いません。

| シナリオ族 | 対象とする実プロセスの課題 |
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

### 5 種のカリキュラム配合（`hflash.MIXTURES`）と 7 軸診断検証スライス

- `core_anchor`：汎用 MIMO と長大無駄時間を中心とした導入カリキュラム（同時故障なし）。
- `full_curriculum`：最初の 8 族を均等にカバーする標準カリキュラム。
- `hard_frontier`：強非線形・境界パーキング・長大無駄時間逆応答の比率を高めた高難度配合。
- `stress_ftc`：低負荷・周期外乱・複合故障を重点強化した耐故障制御カリキュラム。
- `nodiff_curriculum`：全 9 族を網羅し `step_load_shock`（18%）を強化した、ブラックボックス Online DAgger・非対称 RL 向け標準配合。

`hflash.build_val_slices_v2(seed=2_000_000)` により、長大無駄時間・境界パーキング・ゲイン反転・保存液位連鎖・周期外乱・銘柄切替・ブラインド無ペア制御の 7 軸診断スライスを一括構築できます。

---

## 3. 38 族の第一原理（メカニスティック）プラント群

全 38 族の ODE/DAE プラントは統一されたシンボリック式エンジンでコンパイルされ、解析ヤコビアンと GPU バッチ陰解法ステップに対応します。`hflash.list_plants()` でスイート・分野・特性別に検索でき、`include_contrib=False` を指定するとクリーンルーム MIT 実装の 32 族のみに厳密分離できます。

### 3.1 コアスイート：`core_suite`（24 族・MIT ライセンス）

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
| `bsm1` | `BSM1-v1` | 下水処理 | 145 / 4 / 7 | IWA ASM1 生物脱窒プロセス（永久評価ホールドアウト） |
| `btcol` | `BTColumn-v1` | 石油化学 | 67 / 3 / 16 | 20 段ベンゼン–トルエン蒸留塔・安全トリップ（ホールドアウト） |
| `meoh` | `MethanolCol-v1` | 石油化学 | 61 / 3 / 16 | 18 段非理想 NRTL メタノール–水蒸留塔（ホールドアウト） |
| `debut` | `Debutanizer-v1` | 石油精製 | 193 / 3 / 16 | 30 段多成分デブタナイザー塔・安全トリップ（ホールドアウト） |
| `boiler` | `Boiler-v1` | 発電ボイラ | 3 / 3 / 4 | 160 MW Åström–Bell ドラムボイラ、シュリンク＆スウェル（ホールドアウト） |
| `wo` | `WilliamsOtto-v1` | 化学反応器 | 10 / 3 / 5 | Williams–Otto 反応・デカンタ・循環プラント（ホールドアウト） |
| `mma` | `MMAReactor-v1` | 重合反応 | 5 / 2 / 4 | 発熱 MMA 重合釜、ゲル効果・銘柄感度（ホールドアウト） |
| `cryst` | `Crystallizer-v1` | 晶析分離 | 6 / 2 / 4 | 冷却晶析装置・粒子群収支（ホールドアウト） |
| `boiler2` | `DrumBoiler-v1` | 発電ボイラ | 4 / 3 / 4 | 4 状態ドラムボイラ、偽水位逆応答と安全トリップ（ホールドアウト） |

### 3.2 モダン産業スイート：`modern_suite`（8 族・クリーンルーム MIT）

| キー | エイリアス | 分野 | `nx / nmv / ncv` | 主な動特性・難所 |
|---|---|---|---:|---|
| `fccu` | `FCCU-v1` | 石油精製 | 8 / 3 / 7 | 流動接触分解装置：反応–再生熱循環、CO アフターバーン・差圧トリップ（ホールドアウト） |
| `multidelay_col` | `MultiDelayCol-v1` | 石油化学 | 67 / 3 / 4 | 3×3 Ogunnaike–Ray 蒸留塔、5–47 ステップ不等長可変無駄時間 |
| `fedbatch_bio` | `FedBatchBio-v1` | バイオプロセス | 7 / 3 / 6 | 流加培養リアクタ：時変液量・時変ゲイン・溶存酸素連成（ホールドアウト） |
| `dc_chiller` | `DCChiller-v1` | データセンタ冷却 | 6 / 3 / 6 | チップ直冷 CDU＋チラー、非線形 Gordon–Ng COP・自然冷却境界パーキング（ホールドアウト） |
| `pem_elec` | `PEMElectrolyzer-v1` | クリーンエネルギー | 5 / 4 / 7 | 50 kW PEM 水電解スタック、高速圧力／低速熱慣性、膜差圧トリップ（ホールドアウト） |
| `heat_rxn` | `HeatRxn-v1` | 化学反応器 | 10 / 3 / 5 | 原料–流出物熱交換統合 CSTR、正の熱フィードバックとゲイン反転 |
| `headbox` | `Headbox-v1` | 製紙工業 | 10 / 3 / 5 | 加圧ヘッドボックス、超高速空気クッション圧力＋21 ステップ抄紙輸送遅れ（ホールドアウト） |
| `interacting_tanks` | `InteractingTanks-v1` | 水力・液位 | 5 / 4 / 6 | 直並列 4 タンクポンプ網、ポンプ特性曲線・ヘッダ圧降下・質量保存 |

### 3.3 帰属明記産業ベンチマーク：`contrib_suite`（6 族・物理分離）

`tep` / `tep9`（Tennessee Eastman Process）、`vam`（酢酸ビニルモノマー全工場）、`gaslib`（GasLib-24 ガス輸送網）、`refrig`（IFAC 2018 冷凍サイクル DAE）、`badgwell`（Badgwell 加熱炉）を隔離収録しています。出典・ライセンス表記は [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) を参照してください。MIT のみに限定する場合は `include_contrib=False` を指定できます。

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
1. **Control Room（制御室）**：左から右へ閉ループを直感表現——左に 38 プラント＆9 先験ナビゲータ、中央に主要装置の動的 ISA-101 P&ID・全装置共通のゲイン／無駄時間信号フロー図・結合行列 `K`・特権 `PhysicsState` X-Ray 遅延パイプライン可視化と同期トレンド群、右にコントローラ切替・手動バルブスライダ・6 種 `FaultSpec` リアルタイム故障注入と目標値微調整、下部に再生／単ステップ／`Next Win` 継続バーを配置（`Space` / `→` / `←` / `R` 対応）。
2. **Arena（同条件比較アリーナ）**：同一プラント・同一シード・同一ノイズ・同一イベント上で複数コントローラを並列評価し、AIOGym-Bench H5 スコアカード、同期 P&ID リプレイ、マルチコントローラ比較曲線および厳密 RFC-8259 JSON 出力を提供。
3. **Catalog & Audit（カタログ＆7 関門監査）**：ワンクリックで `hflash.conform()` の 7 項目ゼロリーク監査を実行し、38 プラント（MIT のみ／ホールドアウト／トリップ有無で絞り込み）・9 先験・5 カリキュラム配合比率を一覧・即起動できます。

フロントエンド開発ソースはリポジトリ直下の `studio/`（Vite + React + TypeScript + Tailwind v4）にあり、`cd studio && npm ci && npm run build` で `hflash/studio/static/` を再生成できます。

---

## 6. ベンチマーク仕様と上流自動同期

- 4 段階参照コントローラ・4 つの主要指標・1 つの底上げ防止アンカー・7 関門監査・10 公式スイートの詳細は [docs/aiogym-bench.ja.md](aiogym-bench.ja.md) を参照してください。
- **上流同期ガバナンス**：開発モノレポ `M3rcyzzz/AIOGym2` の `main` へ `hflash/`・`studio/`・`tests_hflash/`・`examples/hflash/`・公式ドキュメントの変更がマージされるたび、GitHub Actions が 7 関門監査と衛生チェックを実行し、クリーンな独立ミラー [`M3rcyzzz/Hflash`](https://github.com/M3rcyzzz/Hflash) へバイト単位で自動同期します。

```bash
# 上流 AIOGym2 からバイト単位同期を検証
python scripts/sync_hflash.py --check

# 独立リポジトリのローカル出力および wheel ビルド
python scripts/export_hflash.py --out /tmp/Hflash --overwrite --build-wheel
```
