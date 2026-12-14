# 指標の用語説明

指標ごとに、見ているものが異なる。
検出は mAP、領域は mIoU、追跡は MOTA・IDF1・HOTA、逆走判定は precision・recall・誤報件数／時間で見る。
これらを同じ「精度」として横並び比較しない。

## 逆走判定の指標

| 用語 | 意味 |
|---|---|
| TP | 本当に逆走で、正しく検知した件数 |
| FP | 逆走ではないのに逆走と判定した誤報 |
| FN | 本当に逆走なのに見逃した件数 |
| TN | 逆走ではなく、正しく正常と判定した件数 |

### precision

「逆走と言ったうち、本当に逆走だった割合」である。

```text
precision = TP / (TP + FP)
```

Liu et al. (2026) の precision 97.62% は、42件を逆走と判定して41件が正しかったという意味である。

### recall

「本当の逆走のうち、検知できた割合」である。

```text
recall = TP / (TP + FN)
```

Liu et al. (2026) の recall 95.35% は、逆走43件中41件を検知し、2件を見逃したという意味である。

### F1

precision と recall のバランスを1つの数にした指標である。
どちらか一方だけ高い場合は、F1も高くなりにくい。

```text
F1 = 2 × precision × recall / (precision + recall)
```

### accuracy

「全部の判定のうち正しかった割合」である。

```text
accuracy = (TP + TN) / (TP + FP + FN + TN)
```

逆走が極端に少ないと、全部を正常と言っても accuracy が高くなるため、主指標には向かない。

### 誤報件数／時間

通常映像を1時間流したときに何回誤報するかを見る指標である。
実運用では、管制側が確認する負担に直結する。

### 検知遅延

逆走が始まってから警報まで何秒かかるかを見る指標である。
候補化までの時間と、確定までの時間を分けて測る。

## 検出の指標

### IoU

予測した箱やマスクと、正解の箱やマスクがどれだけ重なっているかを見る指標である。

```text
IoU = 重なった面積 / 合わせた面積
```

1に近いほど位置が合っている。

### AP

検出のしきい値を変えたときに、precision と recall がどう変化するかをまとめた値である。
簡単に言うと、「見逃しと誤検出のバランスが良いか」を見る指標である。

### mAP

複数クラスについて AP を平均したものである。
COCOでは車、犬、人など80クラスを平均しているため、車両だけの性能ではない。

### mAP50

IoUが0.50以上なら正解として計算する mAP である。

### mAP50-95

IoUの基準を0.50から0.95まで少しずつ厳しくして平均したものである。
位置のずれに厳しいため、mAP50より低い値になる。
YOLOv8nの37.3は、「車両を37.3%しか見つけられない」という意味ではない。

### mask AP / mask mAP

bboxではなく、車両マスクの形が正解とどれだけ合うかを見る指標である。

### AP50

IoU 0.50を正解基準にした AP である。
Mask R-CNNのAP50 58.0は、mask AP 35.7より緩い基準で測った値である。

## 道路・車線領域の指標

### mIoU

道路、車、歩道などのクラスごとに IoU を計算し、平均したものである。
DeepLabv3+のCityscapes mIoU 82.1%は、道路領域だけの正解率ではなく、全クラスの平均である。

### 領域分割のF1

領域分割でもF1が使われるが、その場合は画素単位で precision と recall を計算している。
逆走イベント単位のF1とは、数えている単位が異なる。

## 追跡の指標

### ID switch

同じ車両のIDが途中で別IDに変わる回数である。
少ないほど、同じ車両を長く追えている。

### MOTA

誤検出、見逃し、ID switchをまとめて見る追跡指標である。
検出性能の影響が大きい。

### IDF1

「同じ対象を同じIDで追い続けられたか」を重視する指標である。

### HOTA

検出、対応付け、位置の正確さを総合して見る比較的新しい指標である。

ByteTrackのMOT17でMOTA 80.3、IDF1 77.3、HOTA 63.1という値は、主に歩行者追跡の結果である。
車両でも同じ値になるという意味ではない。

## 速度と計算量の指標

### FPS

1秒間に何フレーム処理できるかを示す。
30 FPSなら、30 FPSで撮影された映像をリアルタイム処理できる目安になる。

### ms

1枚の画像を処理する時間である。
例えば1.21 msなら、理論上は1秒に約826枚処理できる計算である。
ただし前処理や追跡などを含めると、全体は遅くなる。

### params

モデルのパラメータ数である。
多いほど一般にモデルが大きく、計算も重くなりやすい。

### FLOPs

計算量の目安である。
大きいほど計算が多いが、実際の速度はGPUや実装にも左右される。

## その他の記号

### τ（タウ）

Liu et al. (2026) で使われている持続条件のしきい値である。
τ=5なら、逆向きの判定が5回続いたら候補にする、という意味である。
FPSが異なれば秒数も変わるため、フレーム数だけでなく秒数も併記する。

### 95パーセンタイル誤差

誤差を小さい順に並べたとき、95%のデータがその値以下になる境界である。
平均より、たまに大きく外れるケースを見やすい指標である。

## 参考文献

- Liu et al., “Adaptive calibration and spatio-temporal filtering for robust highway wrong-way driving detection,” *Frontiers in Future Transportation* 7, 1935771, 2026. https://www.frontiersin.org/journals/future-transportation/articles/10.3389/ffutr.2026.1935771/full
- Ultralytics, “YOLOv8.” https://docs.ultralytics.com/models/yolov8/
- Zhang et al., “ByteTrack: Multi-Object Tracking by Associating Every Detection Box,” ECCV 2022. https://arxiv.org/abs/2110.06864
- Luiten et al., “HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking,” *International Journal of Computer Vision* 129, 2021. https://arxiv.org/abs/2009.07736
