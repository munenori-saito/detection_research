# 2026-12-16 発表 技術メモ

2026年12月16日の逆走車検知進捗報告で、質問されやすい技術部分をまとめたメモである。
検出、追跡、方向判定、学習、評価について、手法の役割、定量的な数値、弱点、回答方針を整理する。

## 読む順番

1. [01-detection.md](01-detection.md)：検出・セグメンテーション手法
2. [02-tracking-direction.md](02-tracking-direction.md)：追跡と方向判定
3. [03-learning-evaluation.md](03-learning-evaluation.md)：学習方法と評価設計
4. [04-qa.md](04-qa.md)：想定質問と回答
5. [05-metrics-glossary.md](05-metrics-glossary.md)：指標の用語説明

## 結論の要約

- 検出器が学習するのは「車両」であり、逆走かどうかは追跡と方向判定で決める。
- Liu et al. (2026) は、DeepLabv3+ の道路マスク、YOLOv8 + ByteTrack、再校正、時間フィルタを統合済みである。
- 本研究の差別化は、車両マスクから推定した接地点と、車線境界までの距離を相互検証することである。
- 追加効果は、A: bbox + 手動ゾーン、B: + 車両マスク接地点、C: + 道路・車線領域、D: + 車線境界の比較で測る。
- 評価の主単位はフレームではなく、車両軌跡または逆走イベントである。

## 重要な定量値

| 項目 | 数値 | 読み方 |
|---|---:|---|
| Liu et al. (2026) precision | 97.62% = 41/42 | システム全体。DeepLabv3+ 単体の値ではない |
| Liu et al. (2026) recall | 95.35% = 41/43 | テスト28動画、5時間超、逆走43イベント |
| Liu et al. (2026) F1 | 96.47% | precision と recall から算出される全体指標 |
| Liu et al. (2026) 持続条件 | τ=5 が検証で最適 | τ=1 は precision 68.29%、τ=8 は recall 77.42% |
| NEXCO公募の基本要件 | 検知率90%以上、誤検知率10%未満 | 現在の実績ではなく公募要件 |
| YOLOv8n COCO mAP50-95 | 37.3 | 640 px、公式表 |
| YOLOv8n-seg mask mAP50-95 | 30.5 | 640 px、公式表 |
| ByteTrack MOT17 | MOTA 80.3、IDF1 77.3、HOTA 63.1 | 歩行者MOT。車両・固定CCTVへそのまま転用しない |

## 注意

- mAP、mask mAP、mIoU、MOTA、イベント単位 precision/recall は測っている対象が異なるため、同じ「精度」として横並び比較しない。
- 論文の数値は、データセット、カメラ、評価単位、検出器、計算環境が異なる。数値を引用するときは条件も一緒に述べる。
- 現在の実装は、v2で YOLO + ByteTrack の検出・追跡を確認済みである。v3のゾーン別方向判定は実装済みだが、成功実行と定量評価はこれからである。

## 主要参考文献

- Liu et al., “Adaptive calibration and spatio-temporal filtering for robust highway wrong-way driving detection,” *Frontiers in Future Transportation* 7, 1935771, 2026. https://www.frontiersin.org/journals/future-transportation/articles/10.3389/ffutr.2026.1935771/full
- 国土交通省「第9回 高速道路での逆走対策に関する有識者委員会」資料。https://www.mlit.go.jp/road/ir/ir-council/reverse_run/doc09.html
- Ultralytics, YOLOv8 documentation. https://docs.ultralytics.com/models/yolov8/
- Zhang et al., “ByteTrack: Multi-Object Tracking by Associating Every Detection Box,” ECCV 2022. https://arxiv.org/abs/2110.06864
