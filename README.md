# reservoir_study

リザバーコンピューティング（RC）で時系列の **分類** と **異常検知** を行うための Python ツールキットです。
NumPy/SciPy のみで実装しており、可変長・多変量の時系列をミニバッチでベクトル化して処理します。

## セットアップ

```bash
pip install -r requirements.txt      # または pip install -e .[dev]（Optuna を含む）
python -m pytest                      # テスト
```

データは初回実行時に自動ダウンロードされ、`./data`（環境変数 `RESERVOIR_DATA_DIR` で変更可）にキャッシュされます。

| 用途 | データ | 取得元 |
|---|---|---|
| 分類 | UCR/UEA アーカイブ（既定: `JapaneseVowels`、12次元・可変長・9クラス） | timeseriesclassification.com |
| 異常検知（系列単位） | UCR データを一クラス問題に変換（既定: `ECG5000`、多数派クラス=正常） | 同上 |
| 異常検知（ストリーム） | NAB 単一系列（既定: `realKnownCause/machine_temperature_system_failure.csv`）または複数系列スイート（`--source nab_suite`） | github.com/numenta/NAB |
| 動作確認 | 合成データ（波形分類 / 異常注入） | ローカル生成 |

## 使い方

### CLI

```bash
# 分類 (UCR/UEA)
python -m reservoir classify --dataset JapaneseVowels

# 異常検知: ECG5000 の正常クラスのみで学習し、テストで評価
python -m reservoir anomaly --source ucr --dataset ECG5000

# 異常検知: NAB 複数系列（既定: realKnownCause+realAWSCloudwatch+realTraffic の31系列、realAdExchange 6系列はホールドアウト）
python -m reservoir anomaly --source nab_suite --holdout realAdExchange

# 異常検知: NAB 単一ストリーム、設定の上書き
python -m reservoir anomaly --source nab --set reservoir.n_units=500 --set model.smooth_window=20

# JSON 設定ファイルを使う / 結果を保存
python -m reservoir classify --config configs/classify_esn.json --output results/jv.json
```

### Optuna によるハイパーパラメータ最適化

```bash
# 分類: 学習データ内の層化3分割CVで精度を最大化 → 最良設定でテスト評価
python -m reservoir optimize classify --dataset JapaneseVowels --n-trials 100

# 異常検知: 正常データのみで学習し、ラベル付き検証データの PR-AUC を最大化
python -m reservoir optimize anomaly --source ucr --dataset ECG5000 \
    --metric pr_auc --reservoirs esn,dts_esn --save-config results/best_ecg.json

# NAB: 複数系列の検証指標の系列平均で選択（単一系列への過適合を防ぐ）
python -m reservoir optimize anomaly --source nab_suite --holdout realAdExchange --n-trials 60

# 探索の制限・固定、途中再開可能なストレージ
python -m reservoir optimize anomaly --source nab --units 200,300 --no-ip \
    --fix reservoir.spectral_radius=0.9 --storage sqlite:///results/nab.db --study-name nab

# 得られた設定はそのまま再利用できる
python -m reservoir anomaly --source ucr --dataset ECG5000 --config results/best_ecg.json
```

* **評価データの扱い**: 最適化中にテストデータは一切使用しません。分類は学習データの交差検証、
  異常検知は「正常データで学習 → ラベル付き検証データで評価」（UCR: 検証分割 / NAB: 検証区間）。
* **探索空間**（define-by-run）: リザバー種別（`esn` / `dts_esn` / `ngrc` / `deep_esn`）、ユニット数、スペクトル半径、
  入力・バイアススケール、漏れ率（DTS-ESN は `leak_max` と `leak_min` 比）、トポロジー（random / SCR / CRJ と π 符号入力）、
  IP の有無と `ip_std`・`ip_lr`、NG-RC の `delays`・`stride`・`order`、Deep ESN の層数・層毎の漏れ率減衰・層間スケール、
  双方向化の有無、分類表現（モデル空間の PCA 次元を含む）とリッジ係数、異常スコア方式・washout・平滑化窓・共分散縮小。
* **サンプラ / 枝刈り**: 多変量 TPE（seed 固定）+ MedianPruner（分類では fold ごとに中間値を報告）。
  不正な組み合わせ（例: NG-RC の特徴次元過大）は自動的に枝刈りされます。
* Python からは `reservoir.optimize.optimize(task, data, n_trials=..., space=SearchSpace(...))` が `(study, best_config)` を返します。

### Python API

```python
from reservoir import build_classifier, build_detector
from reservoir.data import load_ucr, load_ucr_anomaly

X_tr, y_tr = load_ucr("JapaneseVowels", "train")
X_te, y_te = load_ucr("JapaneseVowels", "test")
clf = build_classifier({
    "reservoir": {"type": "esn", "n_units": 300, "spectral_radius": 0.9, "seed": 0},
    "model": {"representation": "last_mean", "alpha": 1.0},
}).fit(X_tr, y_tr)
print(clf.evaluate(X_te, y_te))

ds = load_ucr_anomaly("ECG5000")            # 学習は正常系列のみ
det = build_detector({"reservoir": {"type": "esn", "include_input": True},
                      "model": {"method": "prediction"}}).fit(ds.X_train)
scores = det.score_samples(ds.X_test)       # 大きいほど異常
```

## 設計

```
reservoir/
├── data/            # .ts パーサ, UCR/UEA・NAB ローダ, 合成データ, 前処理
├── reservoirs/      # リザバー本体（BaseReservoir を継承）とトポロジー生成
├── readout.py       # リッジ回帰（逐次統計量の蓄積に対応）, ガウス（マハラノビス）スコア
├── representations.py  # 可変長状態系列 → 固定長特徴（last / mean / last_mean / mean_std / model_space）
├── tasks/
│   ├── classification.py  # ReservoirClassifier
│   └── anomaly.py         # ReservoirAnomalyDetector
├── factory.py       # dict 設定からモデルを構築（CLI と最適化で共通）
├── experiments.py   # データ読み込み + 学習 + 評価
├── optimize.py      # Optuna によるハイパーパラメータ最適化
└── cli.py
```

* **分類**: リザバー状態系列 → 固定長表現 → 線形読み出し（one-hot リッジ回帰 or ロジスティック回帰）。
* **異常検知**（学習は正常データのみ）:
  * `prediction`: 読み出しで `horizon` 先の入力を予測し、予測誤差のマハラノビス距離をスコアにする。
  * `state_mahalanobis`: 正常時のリザバー状態分布からのマハラノビス距離。
  * `repr_mahalanobis`: 系列ごとの固定長表現の分布からの距離（系列単位のみ）。
  * 閾値は正常学習データのスコア分位点（既定 99%）、またはラベル付き検証データで F1 最大となる値を選択。
* **データ分割（異常検知）**: UCR は「学習=正常のみ / 検証=正常+異常（ラベルは閾値・ハイパーパラメータ選択にのみ使用）/ テスト」。
  NAB は時系列順に「先頭15%（NAB の probationary 期間）=学習 / 次の35%=検証 / 残り=テスト」。
  ただし学習区間内にラベル付き異常窓がある系列もあるため（machine_temperature では学習区間の16.7%）、
  学習には異常窓を除いた連続した正常区間（`AnomalyStream.normal_train_segments()`）のみを用います。
  スコアは連続したストリーム全体に対して計算します。
* **NAB 複数系列スイート**（`--source nab_suite`）: 系列ごとに同じハイパーパラメータで別々のモデルを学習し、
  指標は系列ごとに計算してから **系列平均（マクロ平均）** します。
  * チューニング系列（`--dataset`、既定 `realKnownCause,realAWSCloudwatch,realTraffic` の31系列）: 検証区間で選択（検証区間に異常がない系列は目的関数から除外）、テスト区間で評価。
  * ホールドアウト系列（`--holdout`）: 最適化には一切使わず、学習区間以降の全体を評価。閾値は正常学習データのスコア分位点のみで決め、
    評価部分のラベルは使いません（学習区間のラベルは他の系列と同様に、異常窓を学習データから除くためだけに使用）。
  * カテゴリ名（`realKnownCause`, `realAWSCloudwatch`, `realAdExchange`, `realTraffic`, `realTweets`）と
    個別系列（`realKnownCause/nyc_taxi.csv`）をカンマ区切りで混在指定できます。

## 実装済みのリザバー機能

| 機能 | 設定 | 参考文献 |
|---|---|---|
| Echo State Network | `type: esn` | Jaeger (2001); Lukoševičius (2012) |
| 漏れ率（Leaky-integrator ESN） | `esn` の `leak_rate`（スカラー or ニューロン毎の配列, 0<a≤1） | Jaeger et al., Neural Networks 20(3) (2007) |
| DTS-ESN（多様な時間スケール） | `type: dts_esn`（`leak_min`, `leak_max`, `leak_distribution`: `loguniform`/`uniform`） | Tanaka et al., Phys. Rev. Research 4, L032014 (2022) |
| NG-RC（次世代RC / 非線形ベクトル自己回帰） | `type: ngrc`（`delays`, `stride`, `order`, `include_constant`） | Gauthier et al., Nature Communications 12, 5564 (2021) |
| IP（Intrinsic Plasticity, tanh 用） | ESN 系の `intrinsic_plasticity: true`（`ip_mean`, `ip_std`, `ip_lr`, `ip_epochs`, `ip_max_sequences`） | Schrauwen et al., Neurocomputing 71 (2008) |
| Deep ESN（多層リザバー） | `type: deep_esn`（`n_layers`, 層毎リスト可: `n_units`/`spectral_radius`/`leak_rate`/`leak_min`/`leak_max`, `inter_scaling`, `layer_type`: `esn`/`dts_esn`, `output_layers`） | Gallicchio, Micheli, Pedrelli, Neurocomputing 268 (2017) |
| 双方向リザバー | `type: bidirectional` + 内側の `reservoir` 設定（`share_weights`）。非因果のため時点ごとの異常スコアには使用不可（自動チェック） | Bianchi et al., IEEE TNNLS 32(5) (2021) |
| リザバーモデル空間表現 | `model.representation: model_space`（`representation_kwargs`: `n_components`, `ridge`） | 同上 |
| 構造化リザバー（DLR / DLRB / SCR / CRJ） | ESN 系の `topology`: `dlr`/`dlrb`/`scr`/`crj`, `topology_kwargs`（`jump_size`, `jump_ratio`, `feedback_ratio`）, `input_weights`: `pi_sign`/`random_sign` | Rodan & Tiňo, IEEE TNN 22(1) (2011); Neural Computation 24(7) (2012) |
| ハイパーパラメータ最適化 | `python -m reservoir optimize ...` / `reservoir.optimize` | Akiba et al., "Optuna", KDD (2019); Bergstra et al., TPE, NeurIPS (2011) |

## ベースライン結果（既定設定, seed=0）

| タスク | データ | 指標 |
|---|---|---|
| 分類 | JapaneseVowels | test accuracy 0.978 |
| 異常検知 | ECG5000 | test ROC-AUC 0.895 / PR-AUC 0.771 |
| 異常検知 | NAB machine_temperature (`smooth_window=20`) | test ROC-AUC 0.830 |

### 漏れ率の効果（`reservoir.leak_rate` のみ変更）

| leak_rate | JapaneseVowels acc | ECG5000 ROC-AUC | 合成データ (`last` 表現) acc |
|---|---|---|---|
| 1.0（標準ESN） | 0.978 | 0.895 | 0.285 |
| 0.5 | 0.986 | **0.973** | 0.480 |
| 0.2 | 0.986 | 0.969 | 0.655 |
| 0.1 | 0.978 | 0.967 | 0.660 |

### DTS-ESN の効果（`reservoir.type=dts_esn`, `leak_max=1.0`）

| leak_min | JapaneseVowels acc | ECG5000 ROC-AUC | NAB ROC-AUC (`smooth_window=20`) | 合成 (`last`) acc |
|---|---|---|---|---|
| 0.01 | 0.981 | 0.975 | 0.761 | **0.705** |
| 0.05 | 0.981 | **0.980** | **0.865** | 0.660 |
| 0.1 | 0.981 | 0.974 | 0.839 | 0.565 |
| (参考) ESN leak_rate=0.5 | 0.986 | 0.973 | 0.843 | 0.480 |

### NG-RC の結果

| 設定 | タスク | 結果 |
|---|---|---|
| k=2, s=1, `mean_std` 表現, alpha=10 | JapaneseVowels | acc **0.989** |
| k=8, s=3, `prediction` | ECG5000 | ROC-AUC 0.806 |
| k=8, s=3, `state_mahalanobis` | ECG5000 | ROC-AUC 0.946 |
| k=8, s=3, `repr_mahalanobis`（`configs/anomaly_ngrc_ecg.json`） | ECG5000 | ROC-AUC **0.992** |
| k=4, s=1, `prediction`, `smooth_window=20` | NAB | ROC-AUC 0.774 |

NG-RC の記憶長は `(delays-1)*stride` ステップに限られるため、1ステップ先予測誤差による異常検知は
周期内の位置を必要とする ECG では弱い一方、二次特徴の時間平均（= 遅延自己共分散）を使う `repr_mahalanobis` では非常に有効でした。

### IP の結果（`ip_epochs=3`, 他の設定は固定）

| 設定 | JapaneseVowels acc | ECG5000 ROC-AUC (ESN a=0.5) | ECG5000 ROC-AUC (DTS-ESN) | NAB ROC-AUC (DTS-ESN) |
|---|---|---|---|---|
| IP なし | 0.986 | 0.973 | 0.980 | 0.865 |
| IP (σ=0.2, η=1e-3) | **0.992** | 0.920 | 0.969 | 0.519 |
| IP (σ=0.5, η=1e-3) | 0.989 | 0.943 | 0.958 | 0.499 |
| IP (σ=0.2, η=1e-4, 1 epoch) | – | – | – | 0.825 |

IP は分類では改善しましたが、異常検知では他のハイパーパラメータを固定したままだと悪化しました。
特に NAB のような単一でゆっくり変化するストリームでは、オンライン IP が **局所的な** 入力統計に追従して
ゲインが過大（最大 2.5 倍程度）になります。IP の実効時定数は約 `1/ip_lr` ステップなので、ストリームでは
`ip_lr` を小さく（≤1e-4）するのが安全です。IP の有無と `ip_lr` は Optuna の探索対象に含めます。

### Deep ESN の結果（3層×100ユニット、合計300ユニット）

| 設定 | JapaneseVowels acc | ECG5000 ROC-AUC | NAB ROC-AUC |
|---|---|---|---|
| leak 0.5, inter_scaling 1.0 | 0.981 | 0.942 | 0.804 |
| leak [0.8, 0.4, 0.2]（上位層ほど遅い） | **0.986** | 0.903 | 0.805 |
| DTS-ESN 層（leak_min 0.05） | 0.981 | **0.959** | 0.745 |
| leak 0.5, inter_scaling 0.2 | 0.976 | 0.931 | **0.825** |

同じ総ユニット数では、手動設定の Deep ESN は単層の ESN / DTS-ESN を上回りませんでした（ECG5000: 単層 DTS-ESN 0.980）。
層数・層毎の漏れ率・層間スケールは相互作用が強いため、Optuna での同時最適化を前提とした機能です。

### 双方向リザバー / モデル空間表現の結果（ESN 300ユニット, leak 0.5）

| 設定 | JapaneseVowels acc | ECG5000 ROC-AUC (`repr_mahalanobis`) |
|---|---|---|
| 単方向 + `last_mean` / `mean` | 0.986 | **0.993** |
| 双方向 + `last_mean` / `mean` | 0.986 | 0.991 |
| 単方向 + `model_space` (D_r=50) | 0.981 | 0.986 |
| 双方向 + `model_space` (D_r=50, `configs/classify_bidirectional_model_space.json`) | 0.984 | 0.992 |
| 双方向 + `model_space` (D_r=20) | 0.870 | – |

モデル空間表現は PCA 次元 `n_components` に敏感です（JapaneseVowels は系列長 7〜29 と短いため、D_r が小さいと情報が不足）。

### 構造化リザバーの結果（300ユニット, leak 0.5, input_scaling 0.3）

| トポロジー / 入力重み | JapaneseVowels acc | ECG5000 ROC-AUC | NAB ROC-AUC |
|---|---|---|---|
| random / uniform | 0.981 | **0.963** | **0.842** |
| SCR / uniform | 0.978 | 0.937 | 0.831 |
| SCR / pi_sign（完全に決定論的） | 0.981 | 0.953 | 0.834 |
| CRJ / uniform | 0.978 | 0.952 | 0.838 |
| CRJ / pi_sign（完全に決定論的） | 0.978 | 0.944 | 0.834 |
| DLRB / pi_sign | **0.984** | 0.934 | 0.812 |

論文の主張どおり、乱数を一切使わない単純な構造（SCR/CRJ + π 符号入力）でもランダムリザバーに近い性能が得られます。

## Optuna 最適化の結果（seed=0, テストデータは最適化に未使用）

| タスク | 試行数 | 最適化指標（CV / 検証） | テスト結果 | 選ばれた構成 |
|---|---|---|---|---|
| JapaneseVowels 分類 | 60（枝刈り 29） | CV acc 0.9926 | acc 0.984 / macro-F1 0.985 | 双方向 Deep ESN（2層×500, leak [0.12, 0.026]）+ `last_mean` |
| ECG5000 異常検知 | 40 | 検証 ROC-AUC 0.9985 | **ROC-AUC 0.993 / PR-AUC 0.985 / F1 0.968** | 双方向 ESN（CRJ + π 符号入力 + IP, leak 0.27）+ `repr_mahalanobis` |
| NAB machine_temperature | 60 | 検証 ROC-AUC 0.993 | ROC-AUC 0.721 | DTS-ESN（SCR）+ `state_mahalanobis` |

**NAB での注意点**: 単一系列（machine_temperature）では検証区間に異常窓が **1 つ** しかないため、Optuna はその 1 事象に過適合し、
手動設定（DTS-ESN leak_min=0.05: テスト ROC-AUC **0.892**）よりテスト性能が低くなりました。→ 下記「NAB 複数系列での検証」で対処。

### NAB: 学習区間から異常窓を除外した後の結果（`smooth_window=20`）

| 設定 | 修正前 テスト ROC-AUC | 修正後 検証 / テスト ROC-AUC |
|---|---|---|
| ESN（既定） | 0.830 | 0.733 / 0.870 |
| ESN leak 0.5 | 0.843 | 0.766 / 0.867 |
| DTS-ESN leak_min 0.05 | 0.865 | 0.841 / **0.892** |
| NG-RC k=4, s=1 | 0.774 | 0.764 / 0.828 |

（上の各機能の節にある NAB の数値は修正前の学習データによるものです。）

## NAB 複数系列での検証（`--source nab_suite`）

単一系列の検証区間は異常が 0〜2 事象しかなく、ハイパーパラメータ選択の目的関数として不安定です。
そこで複数系列の検証指標の **系列平均** を目的関数にし、さらに最適化に一切使わない **ホールドアウト系列**（別カテゴリ）で汎化を確認しました。
数値はすべて系列平均の ROC-AUC（ホールドアウト = realAdExchange 6系列）。

| Optuna のチューニング系列 | 試行（完了/枝刈り） | 検証 → テスト（差） | ホールドアウト |
|---|---|---|---|
| 1系列（machine_temperature, 旧方式） | 60 / 0 | 0.993 → 0.721（自系列）、7系列テストでは 0.597 | 0.357 |
| 7系列（realKnownCause） | 71 / 79 | 0.841 → 0.722（0.12） | 0.411 |
| **31系列（既定: realKnownCause + realAWSCloudwatch + realTraffic）** | 18 / 42 | **0.720 → 0.659（0.06）** | **0.542** |

同じ31系列スイートでの手動設定（`smooth_window=20`）:

| 設定 | 検証 | テスト | ホールドアウト |
|---|---|---|---|
| ESN（既定） | 0.577 | 0.614 | **0.629** |
| ESN leak 0.5 | 0.625 | 0.626 | **0.648** |
| DTS-ESN leak_min 0.05 | 0.637 | 0.658 | 0.614 |
| 7系列で選んだ Optuna 設定 | 0.571 | 0.521 | 0.411 |

* チューニング系列を増やすほど検証→テストの差が縮み（0.12 → 0.06）、31系列では Optuna 設定がテスト区間で最良の手動設定と同等になりました。
* 一方、別カテゴリ（広告取引の CPC/CPM 系列）への転移では、単純な ESN の方が良い結果でした。
  カテゴリ間で最適なハイパーパラメータが大きく異なるため、実運用では **対象と同種の系列でチューニングする** ことを推奨します。
* 7系列で選んだ設定が31系列のテストで 0.521 に落ちることからも、少数系列でのチューニングは依然として過適合しやすいと言えます。
