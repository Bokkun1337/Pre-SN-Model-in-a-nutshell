# Pre-SN 3-Zone Toy Model

Pre-supernova silicon burning を簡略化した 3-zone toy model の作業用リポジトリです。  
`core / burning shell / envelope` の 3 領域を用いて、温度・密度・組成・ニュートリノ放射の時間発展を追います。

このリポジトリには、段階の異なる複数の実装が入っています。

- `presn_three_zone_extended.py`
  - 外部テーブルなしで動く拡張 toy model
  - 熱的ニュートリノ冷却と electron capture を含む
- `three_zone_presn_neutrino_v4.py`
  - MESA 由来 EOS / weak / ReacLib 資産を読む準静的モデル
- `three_zone_presn_neutrino_v5.py`
  - `v4` をベースに dynamic-collapse branch を加えたモデル
- `three_zone_presn_neutrino_v5_2.py`
  - `v5` を基に quasi-static branch の熱力学変数を `rho / s / Ye` ベースへ組み替えた版
  - `T` は EOS 逆解から出し、`Ye` を独立状態変数として進める
- `three_zone_presn_neutrino_v6.py`
  - `v5` を基に熱力学変数の持ち方を見直している実験版
  - 現状は正常動作しないため、公開版の推奨実装ではない
- `three_zone_presn_neutrino_v5.cpp`
  - `v5` の C++ ランナー
  - `quasi_static / dynamic_from_start / dynamic_switch` を C++ で実行
- `three_zone_presn_neutrino_v5_2_cpp`
  - `v5_2` の C++ ランナー
  - 実装は `include/presn_v5_2/` と `src/presn_v5_2/` に分割
  - `rho / s / Ye` ベースの状態と EOS 逆解を C++ 側で実行
- `presn_three_zone_extended.cpp`
  - `presn_three_zone_extended.py` の standalone C++ 移植版

## Highlights

- 3-zone の nested structure を使った pre-SN toy model
- Si burning, IGE growth, `Y_e` evolution の簡略追跡
- pair / photo / plasma neutrino cooling の分離
- weak-process bookkeeping を含む `v4` / `v5`
- MESA 由来 EOS / weak tables / ReacLib 簡約資産の利用
- Python 実装に加えて、依存の少ない C++ 実装を同梱
- `v5` 相当の C++ 実行器では EOS / weak / route 資産を C++ から直接読む
- `v5_2` C++ 実行器では CSV 出力から multi-panel 診断図を一括生成可能

実行でできる CSV / 図 / 結果テキストは、デフォルトでは `outputs/` に保存されます。

## Current Status / Known Issues

公開前の現状整理として、当面の基準実装は `v5` 系です。`v6` は同梱されていますが、まだ公開版としては扱っていません。

- `three_zone_presn_neutrino_v5.py` / `three_zone_presn_neutrino_v5.cpp`
  - いまの公開候補です。ただし、既知の物理的制限があります。
- `three_zone_presn_neutrino_v6.py`
  - 熱力学の再設計を試している実験版です。
  - 現時点では正常に動作しません。少なくとも既定実行では summary 出力中に停止するため、再現計算や公開版の利用先としては非推奨です。

`v5` の主な問題点は次の通りです。

- quasi-static branch が実質的に virial-temperature closure に強く依存しており、`rho` と `T` を独立に動かせません。
- `rho_core_init` や初期半径を変えても、rho-T 平面では似た high-entropy / virial branch に乗りやすく、低エントロピー側へ移りにくいです。
- その結果、rho-T track の傾きが急になりやすく、collapse onset に近づくときの圧縮の見え方が不自然になりやすいです。
- dynamic branch でも luminosity は上がりますが、密度の追い上がりや NSE への接近感はまだ弱いです。
- `nu_e` と `anti-nu_e` の number luminosity や平均 energy が近く出やすく、deleptonization の非対称性が十分に出ていません。
- 現行の `Y_e` は reduced composition network に強く縛られており、independent な deleptonization variable としては不十分です。

次の改善方針としては、core の独立変数を `rho, s, Ye, composition/progress variables` に寄せ、温度を EOS inversion で求める設計へ移すことを想定しています。その再設計が安定化するまでは、`v5` を既知の制限つき基準版、`v6` を非公開相当の実験版として扱います。

## Repository Layout

```text
.
├── README.md
├── preSN_3zone_toymodel_notes.md
├── LANGUAGE_MIGRATION.md
├── presn_config.py
├── inlist_presn_example
├── inlist_presn_v5_example
├── inlist_presn_v5_2_example
├── inlist_presn_v5_2_trial_dynamic_example
├── presn_three_zone_extended.py
├── presn_three_zone_extended.cpp
├── three_zone_presn_neutrino_v5.cpp
├── include/presn_v5_2/
├── src/presn_v5_2/
├── analyze_presn_v5_2_csv.py
├── analyze_presn_cpp.py
├── export_cpp_assets.py
├── run_three_zone_presn_neutrino_v5.py
├── run_three_zone_presn_neutrino_v5_2.py
├── three_zone_presn_neutrino_v4.py
├── three_zone_presn_neutrino_v5.py
├── three_zone_presn_neutrino_v5_2.py
├── three_zone_presn_neutrino_v6.py
├── build_mesa_eos_tables.py
├── build_minimal_rates_assets.py
├── Makefile
├── data/
│   ├── mesa_eos_tables_v1.npz
│   ├── mesa_eos_core_table.csv
│   ├── mesa_eos_burn_table.csv
│   ├── mesa_weak_minimal_v1.npz
│   ├── mesa_weak_minimal_v1_cpp.txt
│   ├── reaclib_approx21_minimal_v1.npz
│   ├── reaclib_approx21_minimal_v1_cpp.csv
│   └── ...
└── mesa_eos_module/
    ├── src/generate_mesa_eos_table.f90
    └── make/makefile
```

## Model Summary

基本の考え方は、星を次の 3 領域に分けることです。

1. `core`
   - 最も高温高密度な Si-burning 領域
2. `burn shell`
   - 外側の高温 shell
3. `envelope`
   - 固定された外層 reservoir

幾何は独立球ではなく、常に

`R_core < R_burn < R_env`

となる nested structure で扱います。詳しいメモは [preSN_3zone_toymodel_notes.md](preSN_3zone_toymodel_notes.md) にあります。

## Quick Start

このリポジトリを初めて触る場合は、まず `v5_2` の C++ ランナーを使うのが一番わかりやすいです。  
理由は次の通りです。

- `rho / s / Ye` ベースの状態変数で動く
- EOS 逆解を C++ 側で持っている
- CSV を広めに吐くので、あとから診断図だけ作り直しやすい
- 依存は `clang++` と Python の `numpy / matplotlib` 程度で済む

### 1. まず用意するもの

- C++17 が通る `clang++` または `g++`
- Python 3
- `numpy`
- `scipy`
- `matplotlib`

ローカルの最小セットアップ:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 2. 設定ファイルの考え方

このリポジトリの主要ランナーは、MESA の inlist に近い section ベース設定を読みます。

- `&params`
  - 物理パラメータ、停止条件、solver mode
- `&y0`
  - 初期条件
- `&run`
  - 実行時間、内部刻み、CSV 出力先
- `&plot`
  - Python runner 側の図と summary 出力先

代表的な設定ファイル:

- `inlist_presn_example`
  - `presn_three_zone_extended.py`
  - `presn_three_zone_extended.cpp`
  - `analyze_presn_cpp.py`
- `inlist_presn_v5_example`
  - `run_three_zone_presn_neutrino_v5.py`
  - `three_zone_presn_neutrino_v5.cpp`
- `inlist_presn_v5_2_example`
  - `three_zone_presn_neutrino_v5_2_cpp`
- `inlist_presn_v5_2_trial_dynamic_example`
  - 終盤で冷却ランになりにくい、試行用の `dynamic_from_start` 設定

CLI からは `--set section.key=value` で 1 個ずつ上書きできます。

例:

```bash
./three_zone_presn_neutrino_v5_2_cpp \
  --config inlist_presn_v5_2_example \
  --set params.solver_mode=dynamic_from_start \
  --set run.csv_path=outputs/my_case.csv
```

## Quick Start: Recommended `v5_2` C++

### 1. ビルド

```bash
make three_zone_presn_neutrino_v5_2_cpp
```

この実行器のソースは次に分かれています。

- `include/presn_v5_2/presn.hpp`
  - 共通 struct と関数宣言
- `src/presn_v5_2/config.cpp`
  - inlist / CLI override 読み込み
- `src/presn_v5_2/resources.cpp`
  - EOS / weak / ReacLib 資産読み込み
- `src/presn_v5_2/model.cpp`
  - 状態展開、microphysics、rhs、event 判定、branch integration
- `src/presn_v5_2/io.cpp`
  - 広い診断列を持つ CSV 出力
- `src/presn_v5_2/main.cpp`
  - 実行エントリポイント

### 2. まずは標準設定で回す

```bash
./three_zone_presn_neutrino_v5_2_cpp --config inlist_presn_v5_2_example
```

出力:

- `outputs/three_zone_presn_neutrino_v5_2_cpp.csv`
- 標準出力 summary

### 3. 短い quick check

まずビルド確認だけしたいときはこれで十分です。

```bash
./three_zone_presn_neutrino_v5_2_cpp \
  --config inlist_presn_v5_2_example \
  --set run.t_end_days=0.001 \
  --set run.dt_internal=10 \
  --set run.output_points=50 \
  --set run.csv_path=outputs/v5_2_cpp_quick.csv
```

### 4. 冷却ランを避けた試行ラン

終盤の `t_fin - t` 診断を見たい場合は、こちらの trial inlist を使うのを推奨します。

```bash
make run_v5_2_trial
```

これは中で

```bash
./three_zone_presn_neutrino_v5_2_cpp --config inlist_presn_v5_2_trial_dynamic_example
```

を呼びます。

この設定の意図:

- `solver_mode = "dynamic_from_start"`
- `dynamic_velocity_init = "zero"`
- `dynamic_v_stop = 1e99`
  - 速度停止で即終了しないようにする
- core / burn の `rho` と `s` を少し collapse 側に寄せる
- `dt_internal = 1e-4`
  - 終盤の `t_fin - t` 対数軸を細かく取る

出力:

- `outputs/v5_2_trial_dynamic.csv`

### 5. CSV から診断図を作る

```bash
.venv/bin/python analyze_presn_v5_2_csv.py --csv outputs/v5_2_trial_dynamic.csv
```

生成物:

- `outputs/v5_2_trial_dynamic_group1.png`
- `outputs/v5_2_trial_dynamic_group2.png`
- `outputs/v5_2_trial_dynamic_summary.txt`

`group1` は `t_fin - t` を横軸にした時系列診断です。

- Temperature
- Density
- Electron Fraction
- Core Composition
- Burn Composition
- Luminosity
- Number Luminosity
- Mean Energy
- Core Timescales
- Stability Proxies
- Acceleration
- Radius

`group2` は比較図です。

- `rho-T` track
  - `log10 rho_c` と `log10 T_c`
  - デフォルト軸範囲は `3.5 <= log10 rho_c <= 15.0`
  - `8.5 <= log10 T_c <= 11.5`
- Entropy-Time
  - `s/k_B` per baryon

必要なら `rho-T` パネルのレンジは CLI で変えられます。

```bash
.venv/bin/python analyze_presn_v5_2_csv.py \
  --csv outputs/v5_2_trial_dynamic.csv \
  --rho-log-min 4.0 \
  --rho-log-max 14.5 \
  --temp-log-min 8.7 \
  --temp-log-max 11.3
```

### 6. 便利な make ターゲット

```bash
make three_zone_presn_neutrino_v5_2_cpp
make run_v5_2_cpp
make run_v5_2_trial
make analyze_v5_2_csv
```

## Quick Start: Other Runners

### A. Python `v5` runner

```bash
.venv/bin/python run_three_zone_presn_neutrino_v5.py --config inlist_presn_v5_example
```

例:

```bash
.venv/bin/python run_three_zone_presn_neutrino_v5.py \
  --config inlist_presn_v5_example \
  --set params.solver_mode=dynamic_switch \
  --set params.dynamic_switch_tauR_ratio=3.0e2 \
  --set plot.figure_path=outputs/v5_dynamic_switch.png \
  --set plot.result_path=outputs/v5_dynamic_switch.txt
```

### B. C++ `v5` runner

```bash
make three_zone_presn_neutrino_v5_cpp
./three_zone_presn_neutrino_v5_cpp --config inlist_presn_v5_example
```

短い確認:

```bash
./three_zone_presn_neutrino_v5_cpp \
  --config inlist_presn_v5_example \
  --set run.t_end_days=0.02 \
  --set run.dt_internal=120 \
  --set run.output_points=80 \
  --set run.csv_path=outputs/v5_cpp_quick.csv
```

`dynamic_switch` 例:

```bash
./three_zone_presn_neutrino_v5_cpp \
  --config inlist_presn_v5_example \
  --set params.solver_mode=dynamic_switch \
  --set params.dynamic_switch_tauR_ratio=4.0e5 \
  --set run.t_end_days=0.05 \
  --set run.dt_internal=120 \
  --set run.csv_path=outputs/v5_cpp_dynamic_switch_quick.csv
```

### C. Standalone extended C++ model

```bash
make presn_three_zone_extended_cpp
./presn_three_zone_extended_cpp --config inlist_presn_example
```

例:

```bash
./presn_three_zone_extended_cpp \
  --config inlist_presn_example \
  --set params.nu_factor_burn=0.12 \
  --set params.tau_nu_to_tau_dyn_trigger=8.0 \
  --set run.csv_path=outputs/case1_cpp.csv
```

解析:

```bash
.venv/bin/python analyze_presn_cpp.py --run-cpp --config inlist_presn_example
```

## Quick Start: Colab

Colab では `v5.2 runner` を使うのが一番扱いやすいです。  
ポイントは、`three_zone_presn_neutrino_v5_2.py` を直接編集せず、inlist 側で path と物理パラメータを変えることです。

Colab 用の notebook テンプレートとして

- `3_zone_preSN_neutrino_v5-2.ipynb`

も同梱しています。

### A. まずファイルを Colab に置く

最低限必要:

- `run_three_zone_presn_neutrino_v5_2.py`
- `three_zone_presn_neutrino_v5_2.py`
- `presn_config.py`
- `inlist_presn_v5_2_example`
- `data/mesa_eos_tables_v1.npz`
- `data/mesa_weak_minimal_v1.npz`
- `data/reaclib_approx21_minimal_v1.npz`

### B. Colab cell example

```python
!pip install numpy scipy matplotlib
```

```python
from pathlib import Path

work = Path("/content/presn_v5_2")
work.mkdir(exist_ok=True)
%cd /content/presn_v5_2
```

```python
# ここに repo 一式を置いた前提
# 例: Drive からコピーする、zip を展開する、git clone する など
```

```python
%%bash
cat > inlist_colab_v5_2 <<'EOF'
&params
solver_mode = "quasi_static"
eos_table_path = "/content/presn_v5_2/data/mesa_eos_tables_v1.npz"
weak_table_path = "/content/presn_v5_2/data/mesa_weak_minimal_v1.npz"
reaclib_path = "/content/presn_v5_2/data/reaclib_approx21_minimal_v1.npz"
/

&y0
rho_core_init = 1.42234077043583e7
s_core_init = 1.7714618043003562e8
Ye_core_init = 0.4996850649350649
Xsi_core = 0.85
Xfe_core = 0.005
Xco_core = 0.015
Xni_core = 0.080
rho_burn_init = 4.172273315233487e6
s_burn_init = 2.2150825334110582e8
Ye_burn_init = 0.4968506493506494
Xsi_burn = 0.35
Xfe_burn = 0.05
Xco_burn = 0.15
Xni_burn = 0.25
/

&run
module_path = "/content/presn_v5_2/three_zone_presn_neutrino_v5_2.py"
/

&plot
show = false
figure_path = "/content/presn_v5_2/v5_2_colab.png"
result_path = "/content/presn_v5_2/v5_2_colab.txt"
/
EOF
```

```python
!python run_three_zone_presn_neutrino_v5_2.py --config inlist_colab_v5_2
```

### C. Colab でパラメータを 1 個だけ変える

```python
!python run_three_zone_presn_neutrino_v5_2.py \
  --config inlist_colab_v5_2 \
  --set params.solver_mode=dynamic_switch \
  --set params.dynamic_switch_tauR_ratio=3.0e2 \
  --set plot.figure_path=/content/presn_v5_2/v5_2_switch.png \
  --set plot.result_path=/content/presn_v5_2/v5_2_switch.txt
```

## Data Assets

`data/` には、モデル実行に使う簡約済みテーブルが入っています。

- `mesa_eos_tables_v1.npz`
  - EOS lookup 用
- `mesa_weak_minimal_v1.npz`
  - weak-process rate 用
- `reaclib_approx21_minimal_v1.npz`
  - strong-route scaling 用
- `mesa_eos_core_table.csv`, `mesa_eos_burn_table.csv`
  - 中間生成物

これらの生成補助として:

- [build_mesa_eos_tables.py](build_mesa_eos_tables.py)
- [build_minimal_rates_assets.py](build_minimal_rates_assets.py)
- [mesa_eos_module/src/generate_mesa_eos_table.f90](mesa_eos_module/src/generate_mesa_eos_table.f90)

があります。

## Migration Status

Python の計算コアを他言語へ移す作業も進めています。

- `presn_three_zone_extended.py`
  - C++ 版あり
- `three_zone_presn_neutrino_v5.py`
  - まだ全面移植前
  - ODE solver, multidimensional interpolation, table assets の移植が必要

移植メモは [LANGUAGE_MIGRATION.md](LANGUAGE_MIGRATION.md) を参照してください。

## Notes

- これは研究・試作向けの toy model であり、完全な stellar evolution code ではありません。
- 物理 fit や closure は簡略化されています。
- 現状は可搬性よりも、モデル整理と比較実験のしやすさを優先しています。

## Citation / Attribution

もし公開用に整える場合は、今後ここに

- 背景文献
- MESA / ReacLib 由来資産の扱い
- 著者名
- 引用形式

を追記するのがおすすめです。
