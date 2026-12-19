# 鄒語（Tsou）長音檔（>30s）強制對齊與切分報告

## 1. 開工前環境與資料檢查摘要
- **Python 版本**: `3.8.20`
- **PyTorch / Torchaudio 版本**: `torch=2.4.1+cu121`, `torchaudio=2.4.1+cu121`
- **MMS_FA 狀態與選用後端**: `torchaudio_mms_fa` — 偵測到 torchaudio 版本為 2.4.1+cu121 (< 2.8)，原生支援 `torchaudio.pipelines.MMS_FA` 與 `torchaudio.functional.forced_align`。
- **Manifest 總筆數**: `2` 筆（其中 `>30s` 長音檔共 `2` 筆，合計 `187.07` 秒 / `0.0520` 小時）

### 長音檔長度分布統計
| 長度區間 | 筆數 | 總秒數 (s) | 總分鐘數 (min) | 總小時數 (hr) |
| :--- | ---: | ---: | ---: | ---: |
| `<=30s` | 0 | 0.00 | 0.00 | 0.0000 |
| `30-60s` | 0 | 0.00 | 0.00 | 0.0000 |
| `60-120s` | 2 | 187.07 | 3.12 | 0.0520 |
| `>120s` | 0 | 0.00 | 0.00 | 0.0000 |

### 字元映射表與 `MMS_FA` 集合外（OOV）字元統計
- **`MMS_FA` 合法字元集**: `a–z`, `'`, blank `-`, wildcard `*`
- **`clean_text` 實際出現的合法字元**: `a, b, c, e, f, g, h, i, k, l, m, n, o, p, s, t, u, v, y, z`

| 集合外字元 | Unicode | 全語料出現次數 | >30s 長音檔出現次數 | Aligner 副本處理規則（輸出仍保留原始 `clean_text` 子字串） |
| :--- | :--- | ---: | ---: | :--- |
| `ʼ` | `U+02BC` | 104 | 104 | 映射為 ''' |
| `ʉ` | `U+0289` | 64 | 64 | 映射為 'u' |
| `N` | `U+004E` | 3 | 3 | 轉為小寫 'n'（保留原始大小寫於輸出文字） |
| `.` | `U+002E` | 2 | 2 | 標點符號（在 aligner 副本中刪除，保留於切分優先權與原始輸出文字） |
| `8` | `U+0038` | 1 | 1 | 在 aligner 副本中刪除（保留於原始輸出文字） |
| `月` | `U+6708` | 1 | 1 | 在 aligner 副本中刪除（保留於原始輸出文字） |
| `3` | `U+0033` | 1 | 1 | 在 aligner 副本中刪除（保留於原始輸出文字） |
| `4` | `U+0034` | 1 | 1 | 在 aligner 副本中刪除（保留於原始輸出文字） |
| `日` | `U+65E5` | 1 | 1 | 在 aligner 副本中刪除（保留於原始輸出文字） |

## 2. 切分前後時數與品質過濾統計
- **本次處理長音檔筆數**: `2` 筆
- **處理前輸入總長**: `187.07` 秒 (`0.0520` 小時)
- **成功救回片段數 (`segments.jsonl`)**: `31` 段，合計 **`174.48` 秒 (`0.0485` 小時)**，救回率 **`93.3%`**
- **被過濾/丟棄數量 (`rejected.jsonl`)**: `0` 筆，合計 `0.00` 秒 (`0.0000` 小時)

### 各過濾條件丟棄統計
| 丟棄原因類別 | 筆數 | 丟棄秒數 (s) | 丟棄小時數 (hr) |
| :--- | ---: | ---: | ---: |
| (無丟棄片段) | 0 | 0.00 | 0.0000 |

## 3. 切出片段長度直方圖 (`duration <= 28.0s`, `n_text_tokens <= 200`)
| 長度區間 | 片段數 | 佔比 (%) | 累計秒數 (s) | 視覺化分布 |
| :--- | ---: | ---: | ---: | :--- |
| `1.0–5.0s` | 9 |  29.0% |   38.55 | ██████ |
| `5.0–10.0s` | 22 |  71.0% |  135.93 | ██████████████ |
| `10.0–15.0s` | 0 |   0.0% |    0.00 |  |
| `15.0–20.0s` | 0 |   0.0% |    0.00 |  |
| `20.0–25.0s` | 0 |   0.0% |    0.00 |  |
| `25.0–28.0s` | 0 |   0.0% |    0.00 |  |

## 4. 抽樣片段對齊邊界與文字檢視（供人工聽檢）
| Segment ID | Source ID | 起訖時間 (s) | 長度 (s) | 對齊分數 | Token 數 | 原始 `clean_text` 子字串 |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `dkhdjANh1q8_16k_0000` | `dkhdjANh1q8_16k` | `0.50 – 4.82` | 4.32 | 0.333 | 18 | yotamo mavʼovʼo ci soezopʉ neso auvusi |
| `dkhdjANh1q8_16k_0001` | `dkhdjANh1q8_16k` | `4.90 – 11.40` | 6.50 | 0.291 | 33 | yonta hisi seikasu maitanʼe panto lahe atʼoca hioa teno ahnote yupoa ʼeno einu ho |
| `dkhdjANh1q8_16k_0002` | `dkhdjANh1q8_16k` | `11.57 – 15.87` | 4.30 | 0.299 | 14 | isi hie peisia afuʼuso te meino |
| `dkhdjANh1q8_16k_0003` | `dkhdjANh1q8_16k` | `16.29 – 22.37` | 6.08 | 0.315 | 34 | hioa tanʼevo zou honci aʼʉntʉ uhne fuengu teno ahnote hioa ʼola hia meesi |
| `dkhdjANh1q8_16k_0004` | `dkhdjANh1q8_16k` | `23.05 – 28.09` | 5.04 | 0.233 | 31 | aiti ho lato uhta cocoeconʉvato teno ahnote hioa ʼo lato hioʼa ci meehupa |
| `dkhdjANh1q8_16k_0005` | `dkhdjANh1q8_16k` | `28.83 – 36.84` | 8.00 | 0.365 | 45 | iʼmi ta couʼatoana tamo maica ci aʼausna ʼemo maica ci lato vunka aʼʉmtʉ nano kakutia ho aiti na ʼenivo |
| `dkhdjANh1q8_16k_0006` | `dkhdjANh1q8_16k` | `37.96 – 44.16` | 6.20 | 0.236 | 36 | iʼmi tanevo ho tetono aiti zou cuʼcoʼso ʼe cono ʼemoo la yachi uhta yachi hupa ho |
| `dkhdjANh1q8_16k_0007` | `dkhdjANh1q8_16k` | `44.62 – 51.44` | 6.82 | 0.204 | 30 | yachi hioa ʼemo maica ci meesi aʉtʉcʉ e fuengu ho koeiya ʼe fuengu |
| `dkhdjANh1q8_16k_0008` | `dkhdjANh1q8_16k` | `51.80 – 57.25` | 5.44 | 0.213 | 34 | ʼemo maica cila lecoeconʉ ta fuengu lahe asngʉca hioʼa maitanʼe atʼhinghi |
| `dkhdjANh1q8_16k_0009` | `dkhdjANh1q8_16k` | `57.55 – 63.01` | 5.46 | 0.363 | 36 | ineʼso noanaʼo ʼe mameoʼi asngʉca yutataveiya tala cocoeconʉ temuso aʼʉmta |
| `dkhdjANh1q8_16k_0010` | `dkhdjANh1q8_16k` | `63.27 – 69.67` | 6.40 | 0.361 | 36 | koeiya ʼe fuengu ho aʼʉmʉtʉa ʼeinua ela hioa tanʼevo iʼmi tamo maica hociso |
| `dkhdjANh1q8_16k_0011` | `dkhdjANh1q8_16k` | `69.91 – 74.89` | 4.98 | 0.360 | 27 | yupoaʼeno koeʼi teno ahnote iʼmi tamo maica ho mʉʼho nomo |
| `dkhdjANh1q8_16k_0012` | `dkhdjANh1q8_16k` | `75.37 – 81.18` | 5.80 | 0.291 | 26 | ʉmnʉ ci aʼausʼna maiholato ʼeno moʼuʼus nu no mahuhupato |
| `dkhdjANh1q8_16k_0013` | `dkhdjANh1q8_16k` | `81.48 – 86.20` | 4.72 | 0.365 | 20 | teno ahnote meehupa ho cinoʼote uhno conoʼemoo |
| `dkhdjANh1q8_16k_0014` | `dkhdjANh1q8_16k` | `86.32 – 90.76` | 4.44 | 0.383 | 17 | ho meino sʉti ʼe acʉcʉhʉ ela oyona |
| `J_Rgg62vcwU_16k_0000` | `J_Rgg62vcwU_16k` | `0.52 – 6.72` | 6.20 | 0.367 | 41 | zou ʼeno pupuzu ta tapangʉ mionʼa miʼna aepʉngʉ ta tonsoha maitane ʼe hihe hioa ci homeyaya |
| `J_Rgg62vcwU_16k_0001` | `J_Rgg62vcwU_16k` | `7.26 – 14.04` | 6.78 | 0.283 | 38 | yonta meesi tanʼevo abohtʉ ʼuka cmoehu kokoeno ʼe hihinʼi hioa mo acʉhʉ naʼno zunli |
| `J_Rgg62vcwU_16k_0002` | `J_Rgg62vcwU_16k` | `15.07 – 21.67` | 6.60 | 0.222 | 33 | zou siolʉa ho sialipai ʼano 8月3.4日 tecʼu maezo meoiʼno meesi ʼe pupuzu |
| `J_Rgg62vcwU_16k_0003` | `J_Rgg62vcwU_16k` | `21.83 – 29.01` | 7.18 | 0.286 | 29 | tfuya yonta tanʼevo teʼonʼa eʉsʼvʉvʉta ʼe couʼatoana ho isi |
| `J_Rgg62vcwU_16k_0004` | `J_Rgg62vcwU_16k` | `29.07 – 34.27` | 5.20 | 0.325 | 28 | hioʼaʼe homeyaya tanʼevo mancisʼa ʼote melʉ aptaptaʉngʉ |
