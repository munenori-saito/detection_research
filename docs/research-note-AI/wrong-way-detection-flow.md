逆走検知の処理フロー「撮影 → 認識（ボックス／セグメンテーション）→ 追跡と方向判定 → 逆走なら知らせる」に沿って、各段階で使える先行研究・モデル・運用事例をまとめたノート。<br>
検出器・追跡器そのものの比較は関連ノート `wrong-way-detection-methods.md` にあるので、ここではフローの各段階の要点と、フロー自体が妥当かどうかの検討を中心に書く。<br>
数値は出典の報告通りで、条件（データセット・GPU・評価単位）が違う数字を横並びで直接比較はできない。

# フロー全体像

```
[段階1] 撮影            固定カメラ（可視光／熱赤外）、設置と校正
   ↓
[段階2] 認識            車両検出（bbox）／道路・車線セグメンテーション
   ↓
[段階3] 追跡と方向判定   ID追跡、車線ごとの正方向との比較、Entry-Exit
   ↓
[段階4] 逆走の確定      連続フレームの持続条件、誤報の棄却（二次検証）
   ↓
[段階5] 知らせる        本人への警告標識、管制センター・警察への発報
```

結論を先に書くと、この段階型フローは論文でも実運用でも主流であり、設計として妥当である。弱点はフローそのものより「素朴な実装」に集中していて、補強策もフローの枠内で提案されている（詳細は「フロー自体の検討」）。

# 段階1：撮影

| ポイント | 内容 | 注意点 |
|---|---|---|
| 固定カメラの再利用 | カメラ方式は既存の監視インフラを再利用でき、路面改変や車載機器が不要な点が利点として挙げられている [1] | 既存カメラの画角・解像度が判定に足りるかは個別確認が要る |
| 熱赤外カメラ | 可視光が弱い夜間・悪天候の代替。米アリゾナ州 I-17 では熱画像カメラ90台・15マイル区間で運用 [2] | 検知方式が変わると後段の「認識」の作りも変わる |
| カメラの回転・振動 | 風・振動・保守で視点が回ると、手動で設定した車線領域と正方向が壊れて順走車を逆走と誤る [1] | 対策として DHash で回転を検知し、道路セグメンテーションを再実行して基準を作り直す方式がある（閾値25.5）[1]。ただし小さなジッターや緩やかなドリフト、ズーム変化は未対応と論文自身が限定している [1] |
| フレームレート | Frontiers 2026 の評価は元映像25 fps を約2.08 fps にサンプリングしたストリーム上で行われている [1] | 処理速度（48.5 FPS）と評価ストリームの fps は別物として読むこと |

# 段階2：認識（検出とセグメンテーション）

車両の検出は YOLO 系（YOLOv8／YOLO11）や RT-DETR が候補で、比較は関連ノートにある。ここではセグメンテーションを扱う。

| 手法 | 何をセグメントするか | フローでの利点 | 注意点 |
|---|---|---|---|
| YOLOv8-seg / YOLO11-seg [3][4] | 車両など各インスタンスのマスク＋bbox を同時出力（YOLO11n-seg は mAPmask 32.0、T4 で 1.8 ms [3]） | マスクの最下点から接地点を bbox 下辺中心より精密に取れる。駐車場の研究では YOLOv8n-seg の接地利用で平均位置誤差 0.732 m → 0.283 m（61.3%改善）と報告 [5] | 駐車場での実証であり、高速道路の逆走への外挿である点に注意。マスクには時間的一貫性がなく、ちらつきが追跡を不安定にしうる |
| Mask R-CNN [6] | 各 RoI のインスタンスマスク（mask AP 35.7） | マスク精度と研究実績が高く、遮蔽時の輪郭分離や証拠画像の切り出しに強い | 約5 fps と重く、リアルタイム警報用途では YOLO-seg 系に速度で劣る |
| DeepLabv3+（道路セマンティック）[1][7] | 走行可能道路領域のマスク（車両個体は分けない）。Cityscapes 82.1% [7] | 道路マスク→連結成分で車線分割→履歴軌跡の集計で車線別の正方向を自動生成できる [1]。「セグメンテーションが判定基準そのものを作る」最も明確な実例 | 重い（再実行142.5 ms/回）ため、Frontiers ではカメラ回転時だけ実行するイベント駆動の設計 [1] |
| BiSeNet 系 [8] | 道路・車線等のセマンティック領域（リアルタイム型） | 68.4% mIoU・105 FPS（Titan XP）と高速で、道路マスクを高頻度に更新できる | DeepLabv3+ より境界精度が低く、遠方の細い車線境界でマスクが途切れやすい |
| U-Net 系 [9] | 道路領域・車線ラインのマスク | 少ないアノテーションで学習しやすく、独自データでの車線セグメンテーションに向く | 原論文は医用画像で、道路での数値は無い。派生実装の数値を「U-Net の性能」と一般化できない |
| 車線境界検出 RLB-CCTV（非DL）[10] | セグメンテーションではなく車線境界線を検出 | 軽量で解釈しやすく、WrongWay-LVDC で精度95.23%、車線検出は最大11 FPS [10] | 白線の摩耗・影・雨天で境界が消えると車線定義ごと崩れる |

ポイントは、現実の構成は「全部をセグメントする」ではなく、**車両は bbox で追い、道路だけをセグメントして判定基準に使うハイブリッド**だという点である（Frontiers 2026 の構成）[1]。車両のインスタンス・セグメンテーションを主軸にした逆走検知の査読論文は、今回の調査では見つからなかった（研究ギャップ）。

## 手法ごとの論文・先行研究

以下では、各手法について「原論文・公式資料」と「交通・車線・逆走への応用研究」を分けて整理する。応用研究の数値はタスクとデータセットが異なるため、手法同士の単純比較には使わない。

### YOLOv8-seg / YOLO11-seg

- 公式資料：Ultralytics の YOLO11 / YOLOv8 ドキュメント [3][4]。YOLOv8 と YOLO11 には Mask R-CNN のような正式な原論文がなく、公式ドキュメントと実装が一次資料になる。
- 応用研究：Laptiev et al. (2026) は YOLOv8n-seg の車両マスクから接地点を取り、駐車場における平均位置誤差を 0.732 m から 0.283 m へ改善した [5]。逆走そのものではなく、接地点推定の有効性を示す研究である。
- 応用研究：Xing et al. (2026) は改良 YOLO11n-seg で自動車用車線領域をセグメントし、接地点判定、ByteTrack、時間窓内の占有統計を組み合わせて電動二輪車の違反走行を検出した [16]。固定カメラ映像で「セグメンテーションによる空間基準」と「追跡による行動判定」を組み合わせた近い事例である。

### Mask R-CNN

- 原論文：He et al. (2017) は Faster R-CNN にマスク予測枝と RoIAlign を加え、物体検出とインスタンスセグメンテーションを同時に行う Mask R-CNN を提案した [6]。
- 応用研究：Zheng et al. (2019) は交通カメラ映像で Mask R-CNN により車両を検出し、Hungarian 法と Kalman フィルタで追跡して、速度超過、実線越え、制限区域への進入などの異常運転を判定した [17]。逆走専用ではないが、固定カメラにおける検出＋軌跡解析の先行研究である。
- 応用研究：Fang et al. (2023) は ResNeXt、改良 FPN、ECA 注意機構などを用いた改良 Mask R-CNN を提案し、Cityscapes と BDD の交通場面で検出・分割性能を評価した [18]。

### DeepLabv3+（道路セマンティック）

- 原論文：Chen et al. (2018) は DeepLabv3 にデコーダを追加し、atrous separable convolution によって文脈情報と境界精度を両立する DeepLabv3+ を提案した [7]。
- 逆走への応用：Liu et al. (2026) は DeepLabv3+ で走行可能道路領域を抽出し、車線分割と過去の車両軌跡から車線ごとの正方向を生成した。YOLOv8 と ByteTrack による車両追跡、カメラ回転時の再校正、持続条件を組み合わせ、precision 97.62%、recall 95.35% を報告している [1]。
- 6手法の中では、セグメンテーションが逆走判定の基準そのものを作る用途として、最も直接的な先行研究がある。

### BiSeNet 系

- 原論文：Yu et al. (2018) は空間情報を保つ Spatial Path と文脈情報を得る Context Path を組み合わせた BiSeNet を提案し、Cityscapes で 68.4% mIoU、105 FPS を報告した [8]。
- 発展形：Yu et al. の BiSeNet V2 は Detail Branch と Semantic Branch を分離し、Guided Aggregation Layer で統合することで、Cityscapes で 72.6% mIoU、156 FPS を報告した [19]。
- 応用研究：Liu et al. (2023) の ASA-BiSeNet は低照度補正と注意機構を組み合わせて道路車線をセグメントし、71.39% mIoU、約152.5 FPS を報告した [20]。自動運転向けの車線認識であり、固定カメラの逆走検知への直接適用ではない。

### U-Net 系

- 原論文：Ronneberger et al. (2015) は収縮経路、拡張経路、skip connection を持つ U-Net を提案した。もともとは医用画像向けで、強いデータ拡張により少ない注釈画像から学習できることを示した [9]。
- 応用研究：Csato and Mariasiu (2025) は幾何学的 skip connection、空間注意、多尺度検出、Transformer encoder を加えた改良 U-Net を車線検出に適用した。TuSimple と CARLA の組み合わせで mIoU は 0.56 から 0.60 へ改善したが、推論速度は約60 FPS から約23 FPS へ低下した [21]。
- 本プロジェクトでは、少量の独自データで道路・車線マスクを学習させる候補として位置づけられる。

### 車線境界検出 RLB-CCTV

- 主論文：Suttiponpisarn et al. (2022) は画像処理による improved RLB-CCTV で CCTV 映像から車線境界を検出し、DBDD による方向判定と証拠画像撮影を組み合わせた WrongWay-LVDC を提案した。報告精度は 95.23%、車線検出は最大11 FPS である [10]。
- 前身として、Suttiponpisarn の2021年の修士論文でも RLB-CCTV、方向判定、証拠画像撮影を組み合わせた枠組みがまとめられている [22]。
- RLB-CCTV はセマンティック／インスタンスセグメンテーションではなく、車線境界を検出して車線形状を定義する手法である。逆走検知に直接特化している一方、白線の摩耗、影、雨天などで境界が見えなくなると弱い。

### 整理

逆走検知へ直接つながる研究があるのは DeepLabv3+ と RLB-CCTV である。YOLO-seg は接地点推定と車線領域判定で近い応用があり、Mask R-CNN、BiSeNet、U-Net は主に交通映像、道路、車線認識の先行研究として位置づけるのが正確である。

# 段階3：追跡と方向判定

| ポイント | 内容 | 注意点 |
|---|---|---|
| 追跡 | 固定カメラでは ByteTrack が妥当な既定値（関連ノート参照） | 遮蔽と bbox のドリフトで軌跡が壊れると、方向判定まで誤る [1] |
| 車線ごとの正方向 | 画面全体で1本の正方向ではなく、車線ごとに持つことが必須に近い。正方向は手動設定のほか、過去の正常軌跡の集計で自動生成できる [1] | 手動の entry-exit 領域描画は「膨大なラベリング」と批判されている [10] |
| Entry-Exit 法 | 入口・出口エリアの組み合わせで判定する。YOLOv3＋Kalman との組み合わせで精度91.98%の報告 [11] | エリアは手動設定で、カメラが動くと無効になる |

# 段階4：逆走の確定（誤報の棄却）

| ポイント | 内容 | 注意点 |
|---|---|---|
| 持続条件（連続フレーム） | 内積が負の状態が連続Nフレーム続いたら候補化する。Frontiers 2026 では閾値1で precision 68.29%、閾値5で最適（precision／recall とも96.77%）、閾値8では recall 77.42%まで低下 [1] | 誤報抑制と警報の遅れはトレードオフ |
| 擬似運動の除去 | 停車車両や点滅光でも bbox が揺れて「動いた」ように見える。Frontiers は VGG-16 の特徴差分による二次検証でこれを除去した [1] | 二次検証の段を足すと処理と実装が増える |
| 対象の除外 | NEXCO の3Dステレオカメラでは誤検知26件中25件が作業員・歩行者で、AIによる作業員検知の除外を入れた箇所では作業員起因の不要警報が0件になった [12] | 「車両以外をどう落とすか」も判定の一部 |

# 段階5：知らせる

実運用の警報は1つではなく、**本人・管制・警察への同時多段**が標準形である。まず標識で本人に知らせ、継続する場合に当局へ通報する二段構えは、誤報時の当局の負担を下げる設計でもある [13]。

| システム・運用主体 | 検知方式 | 知らせ方・対象 | 報告された実績 |
|---|---|---|---|
| NEXCO 逆走対策カタログ No.13 マイクロ波センサー [12] | 24 GHz マイクロ波、50 ms 毎に計測し方向・速度を解析 | 警告表示板→本人。監視サーバ経由→道路管理者・管制センターへ発報 | 大月JCT の検証（推定約450万台）で逆走・誤検知とも0件。秋田中央IC では乱反射のゴーストによる誤検知33件が、閾値等の対策後に月1.19件→0.14件へ減少。整備費は約2,500万円/箇所 |
| NEXCO 同 No.14 3Dステレオカメラ [12] | 3次元画像解析で移動方向を判別 | 表示板→本人。監視サーバ経由→管制センターへ通知 | 西仙北SIC で逆走検知14件。誤検知26件の主因は作業員で、AI除外の導入後は作業員起因0件。整備費は約1,200万円/箇所 |
| Arizona DOT I-17 [2][14] | 熱画像カメラ90台、15マイル区間、2018年運用開始 | 点滅する Wrong Way 標識→本人。管制センターへアラーム＋映像ポップアップ、情報板→順走ドライバー。同時に州警察へ即時警報 | 検知は100件超で、85%超が本線侵入前にランプ上で自己修正。最初の6か月で33台を検知 [14] |
| Utah DOT [13] | レーダー＋HD／赤外カメラ | LED の Wrong Way 標識→本人。継続走行時のみ管制センターと Highway Patrol へ自動警報 | 初期試験で検知した23人全員が引き返した。追加整備に250万ドル・22箇所 |
| Texas US-281 パイロット [14] | レーダー検知、28出口ランプ＋本線2箇所 | 赤色 LED 標識→本人 | 14か月間で逆走事案が29〜30%減少 |

検知から警報までの遅延について、公的機関が秒数で公表した値は今回の調査では確認できなかった（ADOT は「即時」と定性的に述べるのみ）。ベンダーが主張する「500 ms 未満」などの値は独立評価ではないため、実測値として引用しないこと。

# フロー自体の検討

## 良い点（段階型が支持される根拠）

| 論点 | 根拠 |
|---|---|
| 論文でも実運用でも主流 | Frontiers 2026 は既存研究を「検出器＋追跡＋車線分割＋判定」のカスケードと総括し、自らも採用 [1]。NEXCO・アリゾナ・ユタの実運用もすべて段階構成 [2][12][13] |
| 段ごとに検証できる | Texas の評価では検知精度・検知遅延・標識作動・通知精度を分けて測る枠組みが作られた [15]。段階型だからこそ、どこが悪いか切り分けられる |
| 既存インフラを再利用できる | カメラ方式は既存の監視設備を使え、路面改変が不要 [1] |
| 誤報対策を段ごとに足せる | 持続条件、二次検証、作業員除外など、判定の後ろに検証の段を足す改良が実際に誤報を減らしている [1][12] |

## 弱い点（文書化された失敗モード）

| 論点 | 根拠 |
|---|---|
| 検知の失敗が下流へ伝播する | tracking-by-detection では検出器が落とした車両は追跡できず、軌跡が分断する。Frontiers も遮蔽と bbox ドリフトを既存方式の脆弱性として明記 [1] |
| 停車車両の擬似運動 | 点滅光や bbox の揺れで止まっている車両が動いたように見え、誤判定源になる [1] |
| カメラ回転で手動校正が無効化 | 小さな回転でも固定した車線領域・正方向が壊れる [1] |
| 手動校正の負担 | entry-exit 領域の手描きは「膨大なラベリング」と批判される [10] |
| 環境要因の誤報 | NEXCO カタログの改善記録には、吹雪、夜間の黒色車両、直射日光、車体反射、作業員、除雪車などが誤検知要因として挙がる [12] |
| 単一センサーの構造的限界 | レーダー／マイクロ波は「何か」は分からず歩行者やゴーストを拾い、カメラは方向・速度を直接は測れない [12] |
| 誤報が運用の信頼を壊す | 誤報が続けば運用者が警報を軽視する（alert fatigue）。NEXCO が誤検知件数を月次で追うほど、誤報率は運用の中心指標である [12] |
| 持続条件は警報を遅らせる | 誤報抑制と検知遅延はトレードオフで、閾値設計がそのまま応答速度になる [1] |

## 代替案の位置づけ

- **センサーフュージョン**：実運用の主流はすでに可視光カメラ単独ではなく、レーダー＋カメラ（ユタ）、熱画像（アリゾナ）、マイクロ波（NEXCO）と、検知の段を多センサー化する方向である [2][12][13]
- **自動再校正**：履歴軌跡からの正方向の自動学習と、回転検知時の再構築は、段階型の内部改良として提案されている [1]
- **end-to-end の異常検知**：逆走を「正常からの逸脱」として学習する方式は有望に見えるが、今回の調査では、逆走分野で段階型を上回ったとする査読実証は見つからなかった。「有望だが未実証」と書くのが正確である

## 結論

フロー自体は変える必要がない。批判はフローの素朴な実装（画面全体で1本の正方向、bbox 中心の短時間の変位、単一センサー、1フレーム判定）に集中していて、改良はすべてフローの枠内で起きている。したがって方針は「フローを保ち、弱い段を1つずつ補強する」でよい。

# このプロジェクトへの落とし込み

現在の実装（YOLO＋ByteTrack＋ゾーン別正方向＋連続5フレーム）は、このフローの段階2〜4にあたる。先行研究と比べたときの不足と追加候補は次の通り。

1. 段階1：カメラが回った・ズレた前提がない → DHash 的な視点変化の検知が将来候補 [1]
2. 段階2：道路マスクがないため、道路外の対象（駐車・側道）も判定対象になる → DeepLabv3+ の道路マスクは拡張候補 [1]
3. 段階3：正方向はゾーン手動設定 → 正常軌跡の集計による自動生成が拡張候補 [1]
4. 段階4：持続条件は実装済み。停車車両の擬似運動の棄却が未実装 → 特徴差分や変位量の下限が候補 [1]
5. 段階5：現在は「フラグ表示＋CSV記録」まで → 実運用の形（本人警告と管制発報の分離）は、システム化する場合の設計参考 [2][13]

# 未確認事項

- 公的機関による検知→警報の遅延の秒数値（ベンダー主張のみ存在）
- 車両インスタンス・セグメンテーションを主軸とする逆走検知の査読論文（見つからなかった）
- 接地点の精度改善（0.732 m → 0.283 m）は駐車場での実証で、逆走場面への外挿
- Arizona の事業費は出典により 400万ドル／370万ドルと不一致
- Texas の評価報告書にある検知遅延の実測値そのもの

## Footnotes

[^1]: D. Liu et al., "Adaptive calibration and spatio-temporal filtering for robust highway wrong-way driving detection", Frontiers in Future Transportation, Vol. 7, 1935771, 2026. https://www.frontiersin.org/journals/future-transportation/articles/10.3389/ffutr.2026.1935771/full
[^2]: Arizona Department of Transportation, "A big step forward for ADOT's wrong-way detection and warning system", ADOT News. https://devazdot.gov/node/16525
[^3]: Ultralytics, "YOLO11" model documentation（YOLO11n-seg: mAPmask 32.0 / 1.8 ms, T4 TensorRT10）. https://docs.ultralytics.com/models/yolo11
[^4]: Ultralytics, "YOLOv8" documentation（YOLOv8n-seg: mAPmask 30.5 / 1.21 ms, A100 TensorRT）.
[^5]: Laptiev et al., "An Integrated Vision–Mobile Fusion Framework for Real-Time Smart Parking Navigation", Logistics, Vol. 10, No. 4, 84, 2026（駐車場タスクでの接地点の実証）. https://www.mdpi.com/2305-6290/10/4/84
[^6]: K. He, G. Gkioxari, P. Dollár, and R. Girshick, "Mask R-CNN", ICCV 2017（mask AP 35.7、約5 fps）.
[^7]: L.-C. Chen et al., "Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation" (DeepLabv3+), ECCV 2018（Cityscapes 82.1%）.
[^8]: C. Yu et al., "BiSeNet: Bilateral Segmentation Network for Real-time Semantic Segmentation", ECCV 2018（68.4% mIoU、105 FPS、Titan XP）.
[^9]: O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation", MICCAI 2015.
[^10]: P. Suttiponpisarn et al., "An Autonomous Framework for Real-Time Wrong-Way Driving Vehicle Detection from Closed-Circuit Televisions" (WrongWay-LVDC), Sustainability, Vol. 14, No. 16, 10232, 2022. https://www.mdpi.com/2071-1050/14/16/10232
[^11]: S. Usmankhujaev, S. Baydadaev, and K. Jang Woo, "Real-Time, Deep Learning Based Wrong Direction Detection", Applied Sciences, Vol. 10, No. 7, 2453, 2020. https://www.mdpi.com/2076-3417/10/7/2453
[^12]: NEXCO東日本・中日本・西日本, 「高速道路における逆走対策技術のカタログ化 テーマII」, 2026-10-02. https://www.w-nexco.co.jp/emc/emcpdfs/20261002142242-01.pdf
[^13]: Utah Department of Transportation, "UDOT aims to prevent wrong-way driver crashes with new detection and alert system", UDOT Connect, 2023-12-14. https://connect.udot.utah.gov/2023/12/14/udot-aims-to-prevent-wrong-way-driver-crashes-with-new-detection-and-alert-system/
[^14]: U.S. DOT ITS Deployment Evaluation, "Errant Driving Behavior Countermeasure Systems", Executive Briefing. https://www.itskrs.its.dot.gov/briefings/executive-briefing/errant-driving-behavior-countermeasure-systems
[^15]: M. D. Finley et al., "Evaluation of Wrong-Way Driving Detection Technologies", Texas A&M Transportation Institute, Report 0-7119, Texas DOT, 2024.
[^16]: Xing et al., "A Motorized-Vehicle-Lane Region Segmentation Method for Detecting Illegal E-Bike Riding", Electronics, Vol. 15, No. 22, 5348, 2026. https://www.mdpi.com/2079-9292/15/22/5348
[^17]: X. Zheng, F. Wu, W. Chen, E. Naghizade, and K. Khoshelham, "Show Me a Safer Way: Detecting Anomalous Driving Behavior Using Online Traffic Footage", Infrastructures, Vol. 4, No. 2, 22, 2019. https://www.mdpi.com/2412-3811/4/2/22
[^18]: Fang, Zhang, and Hu, "Improved Mask R-CNN Multi-Target Detection and Segmentation for Autonomous Driving in Complex Scenes", Sensors, Vol. 23, No. 8, 3853, 2023. https://pmc.ncbi.nlm.nih.gov/articles/PMC10146362/
[^19]: C. Yu et al., "BiSeNet V2: Bilateral Network with Guided Aggregation for Real-time Semantic Segmentation", arXiv:2004.02147, 2020（IJCV 2021）. https://arxiv.org/abs/2004.02147
[^20]: Liu, Yi, Ma, and Wang, "ASA-BiSeNet: improved real-time approach for road lane semantic segmentation of low-light autonomous driving road scenes", Applied Optics, Vol. 62, No. 19, pp. 5224–5235, 2023. DOI: 10.1364/AO.486302
[^21]: Csato and Mariasiu, "Effects of Hybridizing the U-Net Neural Network in Traffic Lane Detection Process", Applied Sciences, Vol. 15, No. 14, 7970, 2025. https://www.mdpi.com/2076-3417/15/14/7970
[^22]: P. Suttiponpisarn, "An Autonomous Framework for Real-Time Wrong-Way Driving Vehicle Detection from CCTV", Thammasat University thesis, academic year 2021. http://ethesisarchive.library.tu.ac.th/thesis/2021/TU_2021_6322040400_15943_20298.pdf
