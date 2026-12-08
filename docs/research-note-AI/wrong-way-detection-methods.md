固定式交通監視カメラの映像から逆走車両を検知するための、AI／コンピュータビジョン手法の調査ノート。<br>
前提とする構成は「YOLOで車両検出 → ByteTrackで追跡 → 各車両の進行方向ベクトルと車線の正方向を比較 → 数フレーム連続で逆なら逆走」というベースラインで、各段階の代替・補完手法を調べた。<br>
数値は出典に記載された通りに引用した。研究ごとにデータセットと評価単位（フレーム／トラック／イベント）が違うため、精度の数字を横並びで直接比較はできない。

# 検出

| 手法 | 概要 | 逆走検知への使い方 | 注意点 |
|---|---|---|---|
| YOLOv8 | anchor-freeの単段検出器。公式比較では YOLOv8n は COCO mAP50-95 37.3、3.2M params [1] | 実績が多く、後述の Frontiers 2026 論文でも YOLOv8＋ByteTrack が基盤 [2] | 遠方の小さい車両は入力解像度に依存して漏れやすい |
| YOLO11 | パラメータ効率を改善した後継。公式値では YOLO11n は mAP 39.5／2.6M params、YOLO11m は v8m より22%少ないパラメータで +1.3 mAP [1] | v8 からの置換候補。`model.track()` で検出＋追跡の差し替えが小さい | COCO の数値は一般物体の指標で、固定カメラの車両検出精度を保証しない |
| YOLO26 | NMS-free 推論などを特徴とする Ultralytics の新しい推奨版。公式比較ページでは CPU で YOLO11n より最大43%高速とされる [1] | 新規実装なら候補になる | リリース時期は出典間で食い違いがあり未確認 |
| RT-DETR | Transformer 系のリアルタイム検出器で NMS 不要。RT-DETR-R50 は COCO 53.1% AP、108 FPS（T4）[3] | 精度重視の代替検出器。混雑シーンでの重複ボックス抑制が期待できる | R50 級はエッジには重く、学習・推論基盤が YOLO 系と異なる |
| NanoDet-Plus | FCOS 系の軽量検出器。公式では Plus-m（320px）で COCO mAP 27.0、モデル 1.2MB（INT8）[4] | Jetson 級や CPU のみの環境で「まず動かす」用途 | 精度は YOLO の nano 級より低く、遠方・夜間の取りこぼしが増える前提で設計する |

# 追跡

| 手法 | 概要 | 逆走検知への使い方 | 注意点 |
|---|---|---|---|
| SORT | Kalman フィルタの運動予測＋IoU＋ハンガリアン法のみ。外観特徴なし | 最も単純で、短時間の方向判定だけなら足りる | 遮蔽で ID switch が多いことが原論文でも課題とされる [5] |
| DeepSORT | SORT に深層の外観記述子を追加し、ID switch を45%削減と報告 [5] | すれ違い・遮蔽のあとに ID を維持したい場合 | 外観抽出のコストが毎フレームかかり、車両では車両用 ReID が望ましい |
| ByteTrack | 高信頼の検出を先に照合し、残りに低信頼の検出を第2段で照合する。MOT17 で 80.3 MOTA／63.1 HOTA [6] | **固定カメラの既定値**。遮蔽で信頼度が落ちた車両の軌跡の断片化を抑え、方向ベクトルの連続性が保ちやすい | 外観を使わないため、ID の長期維持には限界がある |
| BoT-SORT | ByteTrack 系にカメラ運動補償と任意で ReID を追加。MOT17 で 80.5 MOTA／65.0 HOTA（ReID版）[7] | 風で揺れる・パンするカメラや、長い遮蔽がある現場 | 計算量と実装の複雑さが増える。完全に静止したカメラでは ByteTrack との差は小さいと予想される |
| OC-SORT | 遮蔽明けの観測から Kalman の誤差を再更新する改良。単一 CPU で 700+ FPS と報告 [8] | 非線形な動きや、遮蔽明けの軌跡ドリフトによる誤判定を減らしたい場合 | 低信頼検出の活用が中核ではないため、検出漏れが多い映像では工夫が要る |

ポイントは、カメラが本当に固定されているなら ByteTrack で十分で、揺れがあるなら BoT-SORT、遮蔽明けのドリフトが誤判定の主因なら OC-SORT、という切り分けなのだ。ただし逆走タスク自体での3者の比較実験は見つからなかった。

# 方向・軌跡判定

| 手法 | 概要 | 逆走検知への使い方 | 注意点 |
|---|---|---|---|
| 進行方向ベクトル vs 車線正方向 | トラックの変位ベクトルと車線の正方向ベクトルの内積の符号で判定し、連続フレームで持続したら確定する | 現在のベースラインの方式。Frontiers 2026 論文も本質的に同じで、内積が負ならカウンタ増加、正ならリセット [2] | 持続の閾値が肝。同論文では閾値1で precision 68.29%、閾値5で最適（F1 96.77%）、閾値8では recall 77.42%まで低下と報告 [2] |
| Entry-Exit 法 | 画面上に入口・出口エリアを定義し、ID が入ったエリアと出たエリアの組み合わせで判定する [9] | ランプなど出入口が限られる場面で解釈しやすく、誤報の理由を説明しやすい | エリアの手動描画が必要で、カメラが動くと無効になる |
| オプティカルフロー | 輝度一定の仮定で画素・特徴点のフレーム間運動を推定する。検出器なしでも運動方向場が得られる | Monteiro et al. はフローの向きを混合ガウスで学習し、逆向きの動きを検出して Kalman で時間検証し、外観で車両確認する3段構成 [10] | 輝度変化・遮蔽に敏感。Monteiro 系の定量指標は原文で未確認 |
| 車線セグメンテーション＋正方向の自動学習 | 道路領域をセグメンテーションして車線に分け、過去の正常軌跡の変位を車線ごとに集計して標準方向を作る | Frontiers 2026 は DeepLabv3+ の道路マスク＋Union-Find で車線分割し、手動の方向注釈への依存を減らした [2] | セグメンテーションの誤りがそのまま判定基準の誤りになる |
| カメラ回転の検知（DHash） | フレームの差分ハッシュを比べ、平均ハミング距離が閾値（同論文では25.5）を超えたら視点回転と判定する [2] | カメラが風や保守で回ったときに正方向の参照を更新し、全車両を逆走と誤報する事故を防ぐ | 小さなジッタや緩やかなドリフトは対象外と論文自身が限定している [2] |
| 軌跡クラスタリング | 正常軌跡をクラスタ化して支配的な経路（車線）を得て、属さない新規軌跡を異常とする [11] | 正方向を手で定義する代わりに、データから車線と方向を学習できる | 十分な量の正常軌跡の蓄積が前提。数値指標は原文で未確認 |

# 異常検知とデータセット

異常検知（正常のみで学習し、再構成誤差や未来フレームの予測誤差を異常スコアとする方式）は、「通常と違う動き」をラベルなしで拾う前段には使えるが、それだけでは逆走と確定できない。警報の確定は方向判定のルール側で行うのが安全である。

| データセット | 概要 | 視点 | 注意点 |
|---|---|---|---|
| UA-DETRAC | 実交通映像100シーケンス、14万フレーム超、車両 bbox 121万件 [12] | 路側の固定カメラ | 検出器・トラッカーの学習と評価向き。ライセンスは未確認 |
| UIT-ADrone | 51動画・約6.5時間。異常10種に「対向方向への走行」を含む [13] | ドローン（高度50–70m） | 固定カメラとは見え方が違う。ライセンスは未確認 |
| TU-DAT | 約280本の実映像＋シミュレーション。事故・異常のデータ [14] | 主に路側カメラ | 論文明記で研究目的のみ・営利不可 [14]。逆走専用ではない |

# 先行研究（逆走検知）

## YOLOv3＋Kalman＋Entry-Exit（Applied Sciences, 2020）[9]

- 構成： YOLOv3-416 で車両検出 → 重心追跡＋IoU＋ハンガリアン法＋Kalman フィルタで追跡 → Entry-Exit 法（エリア A/B/C の入出の組み合わせ、C からの進入は常時逆走）で判定
- 報告指標： 3つのシミュレーションケースの平均で accuracy 91.98%。検出は mAP 90.80%（IoU≥0.75 という独自定義）。24時間の実運用では通過車両5,552台に対し誤検出1件
- 限界： エリアは手動設定で、学習したモデルはその固定カメラ専用と著者自身が述べている

## Adaptive Calibration and Spatio-Temporal Filtering（Frontiers in Future Transportation, 2026）[2]

- 構成： DeepLabv3+ で道路マスク → 車線分割 → YOLOv8＋ByteTrack の過去軌跡の集計で車線別の標準方向を自動構築 → DHash でカメラ回転を検知して再キャリブレーション → 内積＜0 でカウンタ増加、正でリセットし、持続閾値で候補化 → VGG-16 の特徴差分などで停車車両などの擬似運動を除去
- 報告指標： 独自99動画（テスト28動画・逆走43イベント）で precision 97.62%／recall 95.35%／F1 96.47%。全体 48.5 FPS（RTX 2080 SUPER）だが、評価映像は約2.08 fps にサンプリングされている
- 注意： 誤報率 0.12件/時という具体値は二次報道のみで、原論文では未確認。データセットの公開有無も未確認

## WrongWay-LVDC（Sustainability, 2022）[15]

- 構成： 改良 RLB-CCTV で車線境界を自動検出 → 距離ベース方向判定 DBDD → 証拠画像の撮影
- 報告指標： accuracy 95.23%（PC）／94.66%（組込み）、Jetson Nano で 24 FPS
- 注意： DBDD の数式と車両検出器の具体名は未確認

# カメラ以外のセンシング

| 手法 | 概要 | 注意点 |
|---|---|---|
| 熱赤外カメラ | 暗所・悪天候でも車両を捉えられる。米アリゾナ州 I-17 では運用開始後6か月で33台の逆走車両を検知したと報じられている [16] | 数値はメディア経由の引用で、原資料では未確認 |
| マイクロ波／ミリ波レーダ | 進行方向の判別が可能な交通レーダで検知し、警告標識と連動させる [17] | 製品仕様に依存しがちで、学術的な独立評価は乏しい |
| ループ・圧力ストリップ等 | 踏む順序で方向を推定する路面センサ [2] | 設置・保守コストと路面状態の影響が課題 |

# このプロジェクトでの推奨構成

## 初版（再現性と説明のしやすさ優先）

1. 検出は YOLO11n/s（または実績のある YOLOv8n/s）を事前学習のまま使い、車両クラスだけ残す
2. 追跡は ByteTrack の既定値から始める
3. 車線／ゾーンと正方向は手動で定義し、「内積が負が連続5フレーム」で逆走と確定する。あわせて Entry-Exit ラインを1組置き、2方式の一致・不一致をログに残すと誤報の分析がしやすい
4. 評価は「車両トラック／イベント単位」に統一し、フレーム単位の accuracy と混同しない

## 拡張版（精度重視）

1. 検出を YOLO11m や RT-DETR と実測で比較する（COCO の数値だけで決めない）
2. DeepLabv3+ の道路マスクと正常軌跡の集計で、正方向を自動生成する
3. 持続フレーム閾値の感度分析（1〜8）と、特徴差分による誤報の棄却段を追加する
4. カメラが揺れる環境なら DHash の視点変化検知か、BoT-SORT への切替を比べる
5. 異常検知モデルのスコアは並走の分析にだけ使い、警報の確定には使わない

# 未確認事項

- Monteiro et al.（光フロー）と IJASEIT の YOLOv4＋Lucas-Kanade 研究の具体的な精度数値
- UA-DETRAC と UIT-ADrone の利用ライセンス条文
- Frontiers 2026 論文のデータセット公開有無と、誤報率 0.12件/時という値
- WrongWay-LVDC の DBDD の数式と検出器名
- YOLO26 の正確なリリース時期

## Footnotes

[^1]: Ultralytics, "YOLO11 vs YOLOv8 Comparison", Ultralytics Docs. https://docs.ultralytics.com/compare/yolo11-vs-yolov8
[^2]: D. Liu et al., "Adaptive calibration and spatio-temporal filtering for robust highway wrong-way driving detection", Frontiers in Future Transportation, Vol. 7, 1935771, 2026. https://www.frontiersin.org/journals/future-transportation/articles/10.3389/ffutr.2026.1935771/full
[^3]: Y. Zhao et al., "DETRs Beat YOLOs on Real-time Object Detection", CVPR 2024, pp. 16965–16974.
[^4]: RangiLyu, "NanoDet-Plus", GitHub. https://github.com/RangiLyu/nanodet
[^5]: N. Wojke, A. Bewley, and D. Paulus, "Simple Online and Realtime Tracking with a Deep Association Metric", ICIP 2017.
[^6]: Y. Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box", ECCV 2022. https://arxiv.org/abs/2110.06864
[^7]: N. Aharon, R. Orfaig, and B.-Z. Bobrovsky, "BoT-SORT: Robust Associations Multi-Pedestrian Tracking", arXiv:2206.14651, 2022.
[^8]: J. Cao et al., "Observation-Centric SORT: Rethinking SORT for Robust Multi-Object Tracking", CVPR 2023, pp. 9686–9696.
[^9]: S. Usmankhujaev, S. Baydadaev, and K. Jang Woo, "Real-Time, Deep Learning Based Wrong Direction Detection", Applied Sciences, Vol. 10, No. 7, 2453, 2020. https://www.mdpi.com/2076-3417/10/7/2453
[^10]: G. Monteiro, M. Ribeiro, J. Marcos, and J. Batista, "A Framework for Wrong Way Driver Detection Using Optical Flow", conference paper.
[^11]: Z. Fu, W. Hu, and T. Tan, "Similarity Based Vehicle Trajectory Clustering and Anomaly Detection", ICIP 2005.
[^12]: L. Wen et al., "UA-DETRAC: A New Benchmark and Protocol for Multi-Object Detection and Tracking", arXiv:1511.04136.
[^13]: T. M. Tran et al., "UIT-ADrone: A Novel Drone Dataset for Traffic Anomaly Detection", IEEE JSTARS, Vol. 16, pp. 5590–5601, 2023. https://uit-together.github.io/datasets/UIT-ADrone/
[^14]: P. P. Kumar and K. Kant, "TU-DAT: A Computer Vision Dataset on Road Traffic Anomalies", Sensors, Vol. 25, No. 11, 3259, 2025.
[^15]: P. Suttiponpisarn et al., "An Autonomous Framework for Real-Time Wrong-Way Driving Vehicle Detection from Closed-Circuit Televisions", Sustainability, Vol. 14, No. 16, 10232, 2022. https://www.mdpi.com/2071-1050/14/16/10232
[^16]: "Arizona's Thermal Cameras Detect 33 Wrong-Way Drivers in Just 6 Months", The Economic Times（FHWA の評価の引用を含む報道）.
[^17]: AASHTO Journal, "Utah DOT Adding More Wrong-Way Detection Systems".
