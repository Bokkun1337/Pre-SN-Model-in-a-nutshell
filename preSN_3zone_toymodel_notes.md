# Pre-SN 3-Zone Toy Model Notes

## 目的

このノートは、現在の `pre-SN Si burning` toy model が

- どの物理量を持つか
- どの方程式を解いているか
- 各パラメータが何を意味するか
- 何を意図して固定し、何をまだ近似しているか

を、Markdown で整理したものです。

対象は、現在の `core / burning shell / envelope reservoir` 3-zone モデルです。

## モデルの考え方

星全体を次の 3 領域に分ける。

1. `core`
   Si-burning の主領域。最も高温・高密度で、ニュートリノ冷却の主役。
2. `burn shell`
   外側の hot burning shell。弱く燃焼し、core と envelope の間の熱的バッファ。
3. `envelope`
   固定された outer reservoir。最終数日スケールでは内部燃焼に直接参加しない。

重要なのは、zone を独立球として扱わず、半径境界を

`R_core < R_burn < R_env`

とした nested structure で扱う点です。

## 状態変数

現在の動的変数は 4 つです。

1. `log(R_core)`
2. `log(R_burn - R_core)`
3. `X_core`
4. `X_burn`

つまり envelope は動的変数に入っていません。

`R_env` は固定パラメータです。

この変数選びの理由は、

- `R_core > 0`
- `R_burn - R_core > 0`

を自動的に満たし、

`R_core < R_burn < R_env`

を保ちやすくするためです。

## 幾何と密度

### 半径

動的変数から

- `R_core`
- `R_burn = R_core + ΔR_burn`

を作り、

- `R_env = R_env_fixed`

とします。

### shell の代表半径

burn shell の代表半径は、体積平均に対応する

`R_mid_burn = [0.5 (R_core^3 + R_burn^3)]^(1/3)`

を使います。

### 密度

密度は各 zone の体積から定義します。

core:

`rho_core = 3 M_core / (4 pi R_core^3)`

burn shell:

`rho_burn = 3 M_burn / (4 pi (R_burn^3 - R_core^3))`

envelope:

`rho_env = 3 M_env / (4 pi (R_env^3 - R_burn^3))`

この形にしたことで、以前の

- shell が core より内側に来る
- `rho_shell > rho_core` になる

という問題を避けています。

## 温度の与え方

active zone である core と burn shell は、virial 的 closure で温度を与えます。

`T ~ alpha * G M_enclosed mu m_u / (k_B R_eff)`

具体的には

core:

`T_core = alpha_core * G M_core mu_core m_u / (k_B R_core)`

burn shell:

`T_burn = alpha_burn * G M_enclosed,burn mu_burn m_u / (k_B R_mid_burn)`

ここで

`M_enclosed,burn = M_core + 0.5 M_burn`

としています。

envelope は現在、

`T_env = T_env_fixed`

の固定温度です。

## 燃焼

### 燃焼時間スケール

core, burn shell ともに有効時間スケール

`tau_burn(T) = tau_ref * (T / T_ref)^(-n_burn)`

を使います。

core:

`tau_core(T_core) = tau_core_ref * (T_core / T_ref)^(-burn_n_core)`

burn shell:

`tau_burn_shell(T_burn) = tau_burn_ref * (T_burn / T_ref)^(-burn_n_burn)`

### 組成進化

core:

`dX_core/dt = - X_core / tau_core(T_core)`

burn shell:

`dX_burn/dt = - f_mix * X_burn / tau_burn_shell(T_burn)`

ここで `f_mix = shell_mix_factor` は、対流混合により shell の有効燃焼進行が遅く見えることを模擬する係数です。

### 核発熱

core:

`epsilon_nuc_core = q_eff * X_core / tau_core(T_core)`

burn shell:

`epsilon_nuc_burn = q_eff * f_burn * X_burn / tau_burn_shell(T_burn)`

ここで `f_burn = burn_zone_factor` は shell が core より弱く燃えることを表します。

luminosity は

`L_nuc = M * epsilon_nuc`

です。

## ニュートリノ冷却

現在のニュートリノ項は、**スペクトルを持たない energy-integrated toy fit** です。

つまり Kato 2026 の

- flavor 別 number luminosity
- average energy
- energy-dependent spectrum

は、まだ入っていません。

今は各 zone で

`epsilon_nu = epsilon_pair + epsilon_extra`

としています。

### pair-like term

`epsilon_pair = epsilon_nu_ref * f_nu * (rho / rho_nu_ref) * (T / T_ref)^(n_pair)`

### extra term

`epsilon_extra = epsilon_extra_ref * f_nu * (rho / rho_nu_ref) * (T / T_ref)^(n_extra)`

したがって

`epsilon_nu = f_nu * [ epsilon_nu_ref (rho/rho_ref)(T/T_ref)^(n_pair) + epsilon_extra_ref (rho/rho_ref)(T/T_ref)^(n_extra) ]`

です。

現在は

- core: `f_nu = 1`
- burn shell: `f_nu = nu_factor_burn`
- envelope: `epsilon_nu_env = 0`

としています。

つまり envelope はニュートリノ放射源としては切ってあります。

## 熱結合

zone 間熱結合は隣接 zone のみです。

core と burn shell:

`L_cpl_cb = C_cpl_cb * (T_core - T_burn)`

burn shell と envelope:

`L_cpl_be = C_cpl_be * max(T_burn - T_env_fixed, 0)`

重要なのは envelope への熱結合を

`max(T_burn - T_env_fixed, 0)`

にして、**一方向 sink** にしたことです。

これにより envelope から内側へ熱が戻ることはありません。

## エネルギー収支

### core

`L_loss_core = L_nu_core + L_cpl_cb - L_nuc_core`

### burn shell

`L_loss_burn = L_nu_burn + L_cpl_be - L_cpl_cb - L_nuc_burn`

envelope は固定 reservoir なので、内側の ODE には `L_loss_env` を持ちません。

## virial に基づく半径進化

各 active boundary は virial 的な `1/R` の進化を通して動かしています。

基本形は

`d(1/R)/dt = 10 L_loss / (3 G M_enclosed^2)`

です。

このとき

`dR/dt = - R^2 d(1/R)/dt`

なので、内側境界と外側境界の運動から shell 厚みの変化を作ります。

### core boundary

`dInvR_core/dt = 10 L_loss_core / (3 G M_core^2)`

`dR_core/dt = - R_core^2 dInvR_core/dt`

### burn-shell outer boundary

`dInvR_burn/dt = 10 (L_loss_core + L_loss_burn) / (3 G (M_core + M_burn)^2)`

`dR_burn/dt = - R_burn^2 dInvR_burn/dt`

### shell thickness

`d(ΔR_burn)/dt = dR_burn/dt - dR_core/dt`

これを `log(ΔR_burn)` で積分しています。

## いま実際に解いている ODE

状態ベクトルを

`y = [log(R_core), log(ΔR_burn), X_core, X_burn]`

とすると、

1. `d log(R_core)/dt = (1/R_core) dR_core/dt`
2. `d log(ΔR_burn)/dt = (1/ΔR_burn) d(ΔR_burn)/dt`
3. `dX_core/dt = - X_core / tau_core(T_core)`
4. `dX_burn/dt = - shell_mix_factor * X_burn / tau_burn_shell(T_burn)`

です。

## envelope の扱い

現在の envelope は「内側の burning physics に参加しない固定 reservoir」です。

つまり

- `R_env = R_env_fixed`
- `T_env = T_env_fixed`
- `L_nu_env = 0`
- `L_nuc_env = 0`

です。

ただし shell の密度計算には外側境界として入っています。

また、photospheric proxy として

`L_env_phot = 4 pi sigma_SB R_env^2 T_env^4`

を出しています。

現在の fiducial では

- `T_env_fixed = 4000 K`
- `R_env_fixed = 800 R_sun`

なので、RSG 的な

- `L_env_phot ~ 1.5e5 L_sun`

となります。

## 現在の fiducial parameter

### mass

- `M_core = 1.4 Msun`
- `M_burn = 0.8 Msun`
- `M_env = 10 Msun`

### burning

- `q_eff = 4.0e17 erg g^-1`
- `tau_core_ref = 2.0e6 s`
- `tau_burn_ref = 3.0e6 s`
- `burn_n_core = 14`
- `burn_n_burn = 10`
- `burn_zone_factor = 0.03`
- `shell_mix_factor = 0.03`

### neutrino cooling

- `epsilon_nu_ref = 1.2e11 erg g^-1 s^-1`
- `epsilon_extra_ref = 5.0e7 erg g^-1 s^-1`
- `n_pair = 9`
- `n_extra = 6`
- `nu_factor_burn = 0.05`

### coupling

- `C_cpl_cb = 5.0e32 erg s^-1 K^-1`
- `C_cpl_be = 2.0e32 erg s^-1 K^-1`

### virial closure

- `mu_core = 1.75`
- `mu_burn = 1.80`
- `virial_alpha_core = 0.25`
- `virial_alpha_burn = 0.20`

### fixed envelope

- `T_env_fixed = 4000 K`
- `R_env_fixed = 800 R_sun`

## いまのモデルで良くなった点

1. `rho_burn > rho_core` という不自然な状態を避けやすい
2. `R_core < R_burn < R_env` が保たれる
3. envelope が内側と同じ virial collapse に巻き込まれない
4. 10 日積分でも solver が安定しやすい

## まだ足りない点

1. ニュートリノは energy-integrated で、Kato 2026 のような
   - flavor dependence
   - number luminosity
   - average energy
   - spectrum
   は未実装
2. temperature ceiling はまだ残っている
3. core collapse branch と `t_pb = 0` の厳密な接続は未実装
4. envelope を固定したので、wave heating や pre-SN outburst は入っていない

## 次にやるべきこと

1. neutrino process を `pair / photo / plasma` に分ける
2. 必要なら `beta / electron capture` を追加する
3. `L_nu_total`, `L_N`, `⟨E_nu⟩` を分ける
4. `X_core -> 0` を collapse onset の proxy にして `t_pb` を定義する

## 参考にしたスケール感

外側 envelope の固定値は、典型的な pre-SN red-supergiant progenitor の

- `T_eff ~ 3e3 - 5e3 K`
- `R ~ few 10^2 - 10^3 R_sun`

というオーダーを意識しています。

この固定 reservoir 扱いは、

- 内部の最終数日スケールの burning / neutrino physics
- 外層の photospheric structure

をまず分離して見るための簡略化です。

