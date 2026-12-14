# 検出・セグメンテーション手法

## 役割の切り分け

| 役割 | 手法 | 出力 | 本研究での用途 | 弱点 |
|---|---|---|---|---|
| 車両bbox検出 | YOLOv8 | クラス、bbox、信頼度 | 追跡の入力 | 接地点が bbox 下辺中心に固定される |
| 車両インスタンスセグメンテーション | YOLOv8-seg / YOLO11-seg | 車両ごとのマスク | 接地点推定、遮蔽時の分離 | マスクがフレーム間で揺れる |
| 車両インスタンスセグメンテーション | Mask R-CNN | 車両ごとのマスク | 比較・証拠画像 | 計算量が大きい |
| 道路・車線領域 | DeepLabv3+ | 道路などの意味領域 | 所属車線と正方向の基準 | 車両個体は分離しない |
| 道路・車線領域 | BiSeNet / BiSeNet V2 | 意味領域 | 高速な道路マスク更新 | 細かい境界は弱くなりやすい |
| 道路・車線領域 | U-Net系 | 意味領域 | 少量の独自データで学習 | 道路・車線ラベルが必要 |
| 車線境界 | RLB-CCTV | 車線境界 | 境界までの距離、所属の相互検証 | 白線が見えない場面に弱い |

同じ役割の手法は代替関係であり、違う役割の手法は補完関係である。
したがって「YOLO-seg と DeepLabv3+ のどちらが正確か」ではなく、
「車両の接地点」と「道路・車線の基準」をそれぞれ何で得るか、という問いになる。

## 定量値

### YOLOv8 / YOLOv8-seg

Ultralytics 公式表、COCO、入力640 px の値である。
YOLOv8 / YOLO11 には正式な原論文がないため、引用は公式資料として扱う。

| モデル | 指標 | 数値 | 速度 | 備考 |
|---|---|---:|---:|---|
| YOLOv8n | bbox mAP50-95 | 37.3 | CPU ONNX 80.4 ms、A100 TensorRT 0.99 ms | 3.2M params、8.7B FLOPs |
| YOLOv8s | bbox mAP50-95 | 44.9 | CPU ONNX 128.4 ms、A100 TensorRT 1.20 ms | 11.2M params、28.6B FLOPs |
| YOLOv8n-seg | box mAP50-95 / mask mAP50-95 | 36.7 / 30.5 | CPU ONNX 96.1 ms、A100 TensorRT 1.21 ms | 3.4M params、12.6B FLOPs |
| YOLOv8x-seg | mask mAP50-95 | 43.4 | A100 TensorRT 4.02 ms | 大型モデルの上限側の参考値 |

COCO の mAP は一般物体検出の値であり、固定CCTVの車両検出率や逆走検知率ではない。
実運用では、対象カメラ映像で車両クラスの precision/recall、見逃し条件、処理時間を測り直す必要がある。

### Mask R-CNN

He et al. (2017) の COCO test-dev 結果である。

| 構成 | mask AP | AP50 | 速度 |
|---|---:|---:|---:|
| ResNet-101-FPN | 35.7 | 58.0 | Tesla M40 で約195 ms/画像、約5 FPS |
| ResNeXt-101-FPN | 37.1 | 60.0 | より重い構成 |

Mask R-CNN は輪郭分離の比較基準として有用だが、リアルタイム警報の第一候補ではない。
オフライン検証、証拠画像、YOLO-seg のマスク品質比較に使う位置づけが妥当である。

### DeepLabv3+

Chen et al. (2018) の結果である。

| データセット | mIoU |
|---|---:|
| PASCAL VOC 2012 test | 89.0% |
| Cityscapes test | 82.1% |

これは意味セグメンテーション全体の mIoU であり、逆走検知精度ではない。
Liu et al. (2026) では DeepLabv3+ が道路マスクを作り、後段の車線分割と方向判定に使われる。

### BiSeNet / BiSeNet V2

| 手法 | Cityscapes test mIoU | FPS | 備考 |
|---|---:|---:|---|
| BiSeNet Xception39 | 68.4% | 105.8 | 速度寄り |
| BiSeNet ResNet18 | 74.7% | 65.5 | 精度寄り |
| BiSeNet V2 | 72.6% | 156 | GTX 1080 Ti、2048×1024 |
| BiSeNet V2-L | 75.3% | 47.3 | 大型版 |

固定カメラでは道路マスクを毎フレーム更新する必要が小さいため、速度だけでは選ばない。
カメラずれや影の変化へ追随する必要がある場合に、BiSeNet系の高速性が効く。

### U-Net系の車線検出例

Csato and Mariasiu (2025) の TuSimple + CARLA 実験では、標準U-Netが mIoU 0.56、F1 0.69、約60 FPS、
Hybrid U-Net が mIoU 0.60、F1 0.74、約23 FPS であった。
U-Net 原論文の医用画像 IoU は道路・車線精度ではないため引用しない。

### RLB-CCTV / WrongWay-LVDC

Suttiponpisarn et al. (2022) は、車線境界検出 RLB-CCTV、方向判定 DBDD、証拠画像取得 IBI を組み合わせた。
報告値はフレームワーク全体の accuracy であり、RLB-CCTV 単体の境界検出精度ではない。

| 項目 | 数値 |
|---|---:|
| PC版 accuracy | 95.23% |
| 組込み版 accuracy | 94.66% |
| 車線検出速度 | 最大11 FPS |
| 組込み版全体 | 平均24 FPS |

白線の摩耗、影、雨、車両による遮蔽では境界が途切れるため、道路領域マスクとの相互検証が必要である。

## 接地点を改善する根拠

Laptiev et al. (2026) は駐車場の6カメラ映像で YOLOv8n-seg の車両マスクから接地点領域を抽出した。
bbox 基準と比べて、平均位置誤差は 0.732 m から 0.283 m、95パーセンタイル誤差は 1.892 m から 0.908 m に改善し、
セグメンテーションが bbox より良かった割合は 85.3% であった。

これは駐車場の位置推定であり、高速道路の逆走検知で同じ改善幅が出る保証はない。
本研究では、接地点誤差そのものと、所属車線の正解率、誤報件数／時間を測って確認する。

## 質問されやすい点

### Q. YOLO-seg の mask mAP 30.5 は低くないか

A. COCO 80クラス全体の mask mAP50-95 であり、車両だけの固定カメラ性能ではない。
対象映像では車両クラスの見逃し、接地点の安定性、所属車線の正解率で評価する。

### Q. DeepLabv3+ の mIoU 82.1% と Liu et al. の F1 96.47% はどちらが正確か

A. 比較できない。前者は Cityscapes の意味領域、後者は逆走イベント単位のシステム全体指標である。

### Q. Mask R-CNN の方が輪郭は良いのではないか

A. 比較基準としては使う。ただし原論文構成は約5 FPSで、警報用途では YOLO-seg の速度が有利である。
最終的には対象映像で接地点誤差と処理時間を測って選ぶ。

## 参考文献

- Ultralytics, “YOLOv8.” https://docs.ultralytics.com/models/yolov8/
- He, Gkioxari, Dollár, and Girshick, “Mask R-CNN,” ICCV 2017. https://openaccess.thecvf.com/content_ICCV_2017/papers/He_Mask_R-CNN_ICCV_2017_paper.pdf
- Chen, Zhu, Papandreou, Schroff, and Adam, “Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation,” ECCV 2018. https://openaccess.thecvf.com/content_ECCV_2018/html/Liang-Chieh_Chen_Encoder-Decoder_with_Atrous_ECCV_2018_paper.html
- Yu et al., “BiSeNet: Bilateral Segmentation Network for Real-time Semantic Segmentation,” ECCV 2018. DOI: 10.1007/978-3-030-01261-8_20
- Yu et al., “BiSeNet V2: Bilateral Network with Guided Aggregation for Real-time Semantic Segmentation,” 2020. https://arxiv.org/pdf/2004.02147
- Ronneberger, Fischer, and Brox, “U-Net: Convolutional Networks for Biomedical Image Segmentation,” MICCAI 2015. DOI: 10.1007/978-3-319-24574-4_28
- Csato and Mariasiu, “Effects of Hybridizing the U-Net Neural Network in Traffic Lane Detection Process,” *Applied Sciences* 15(14), 7970, 2025. https://www.mdpi.com/2076-3417/15/14/7970
- Suttiponpisarn, Charnsripinyo, Usanavasin, and Nakahara, “An Autonomous Framework for Real-Time Wrong-Way Driving Vehicle Detection from Closed-Circuit Televisions,” *Sustainability* 14(16), 10232, 2022. https://www.mdpi.com/2071-1050/14/16/10232
- Laptiev et al., “An Integrated Vision–Mobile Fusion Framework for Real-Time Smart Parking Navigation,” *Logistics* 10(4), 84, 2026. https://www.mdpi.com/2305-6290/10/4/84
