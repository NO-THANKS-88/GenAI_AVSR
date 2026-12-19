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
- **成功救回片段數 (`segments.jsonl`)**: `15` 段，合計 **`180.59` 秒 (`0.0502` 小時)**，救回率 **`96.5%`**
- **被過濾/丟棄數量 (`rejected.jsonl`)**: `0` 筆，合計 `0.00` 秒 (`0.0000` 小時)

### 各過濾條件丟棄統計
| 丟棄原因類別 | 筆數 | 丟棄秒數 (s) | 丟棄小時數 (hr) |
| :--- | ---: | ---: | ---: |
| (無丟棄片段) | 0 | 0.00 | 0.0000 |

## 3. 切出片段長度直方圖 (`duration <= 28.0s`, `n_text_tokens <= 200`)
| 長度區間 | 片段數 | 佔比 (%) | 累計秒數 (s) | 視覺化分布 |
| :--- | ---: | ---: | ---: | :--- |
| `1.0–5.0s` | 1 |   6.7% |    2.14 | █ |
| `5.0–10.0s` | 1 |   6.7% |    8.02 | █ |
| `10.0–15.0s` | 13 |  86.7% |  170.42 | █████████████████ |
| `15.0–20.0s` | 0 |   0.0% |    0.00 |  |
| `20.0–25.0s` | 0 |   0.0% |    0.00 |  |
| `25.0–28.0s` | 0 |   0.0% |    0.00 |  |

## 4. 抽樣片段對齊邊界與文字檢視（供人工聽檢）
| Segment ID | Source ID | 起訖時間 (s) | 長度 (s) | 對齊分數 | Token 數 | 原始 `clean_text` 子字串 |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `dkhdjANh1q8_16k_0000` | `dkhdjANh1q8_16k` | `0.50 – 15.23` | 14.73 | 0.298 | 63 | yotamo mavʼovʼo ci soezopʉ neso auvusi yonta hisi seikasu maitanʼe panto lahe atʼoca hioa teno ahnote yupoa ʼeno einu ho isi hie peisia afuʼuso te |
| `dkhdjANh1q8_16k_0001` | `dkhdjANh1q8_16k` | `15.31 – 28.09` | 12.79 | 0.279 | 67 | meino hioa tanʼevo zou honci aʼʉntʉ uhne fuengu teno ahnote hioa ʼola hia meesi aiti ho lato uhta cocoeconʉvato teno ahnote hioa ʼo lato hioʼa ci meehupa |
| `dkhdjANh1q8_16k_0002` | `dkhdjANh1q8_16k` | `28.83 – 41.88` | 13.05 | 0.293 | 72 | iʼmi ta couʼatoana tamo maica ci aʼausna ʼemo maica ci lato vunka aʼʉmtʉ nano kakutia ho aiti na ʼenivo iʼmi tanevo ho tetono aiti zou cuʼcoʼso ʼe cono ʼemoo la |
| `dkhdjANh1q8_16k_0003` | `dkhdjANh1q8_16k` | `42.00 – 55.94` | 13.95 | 0.240 | 68 | yachi uhta yachi hupa ho yachi hioa ʼemo maica ci meesi aʉtʉcʉ e fuengu ho koeiya ʼe fuengu ʼemo maica cila lecoeconʉ ta fuengu lahe asngʉca hioʼa maitanʼe |
| `dkhdjANh1q8_16k_0004` | `dkhdjANh1q8_16k` | `56.62 – 70.91` | 14.29 | 0.351 | 85 | atʼhinghi ineʼso noanaʼo ʼe mameoʼi asngʉca yutataveiya tala cocoeconʉ temuso aʼʉmta koeiya ʼe fuengu ho aʼʉmʉtʉa ʼeinua ela hioa tanʼevo iʼmi tamo maica hociso yupoaʼeno koeʼi |
| `dkhdjANh1q8_16k_0005` | `dkhdjANh1q8_16k` | `71.17 – 82.44` | 11.26 | 0.324 | 50 | teno ahnote iʼmi tamo maica ho mʉʼho nomo ʉmnʉ ci aʼausʼna maiholato ʼeno moʼuʼus nu no mahuhupato teno ahnote |
| `dkhdjANh1q8_16k_0006` | `dkhdjANh1q8_16k` | `82.74 – 90.76` | 8.02 | 0.387 | 32 | meehupa ho cinoʼote uhno conoʼemoo ho meino sʉti ʼe acʉcʉhʉ ela oyona |
| `J_Rgg62vcwU_16k_0000` | `J_Rgg62vcwU_16k` | `0.52 – 14.04` | 13.52 | 0.328 | 79 | zou ʼeno pupuzu ta tapangʉ mionʼa miʼna aepʉngʉ ta tonsoha maitane ʼe hihe hioa ci homeyaya yonta meesi tanʼevo abohtʉ ʼuka cmoehu kokoeno ʼe hihinʼi hioa mo acʉhʉ naʼno zunli |
| `J_Rgg62vcwU_16k_0001` | `J_Rgg62vcwU_16k` | `15.07 – 29.01` | 13.94 | 0.251 | 62 | zou siolʉa ho sialipai ʼano 8月3.4日 tecʼu maezo meoiʼno meesi ʼe pupuzu tfuya yonta tanʼevo teʼonʼa eʉsʼvʉvʉta ʼe couʼatoana ho isi |
| `J_Rgg62vcwU_16k_0002` | `J_Rgg62vcwU_16k` | `29.07 – 41.93` | 12.86 | 0.323 | 68 | hioʼaʼe homeyaya tanʼevo mancisʼa ʼote melʉ aptaptaʉngʉ pasunaeno ho otoli maezo ote melʉ bono no yoskʉ ʼemo mavʼovʼo ci isi peisia ci hisi hioʼa |
| `J_Rgg62vcwU_16k_0003` | `J_Rgg62vcwU_16k` | `42.27 – 52.58` | 10.30 | 0.291 | 53 | miocʼo acʉhʉ miʼusnu ta Noachipa ci lato acʉha koeia acʼʉhʉ ta avʼu yaeza ate pela avʼa ampʉnpa so koica tanʼevo. |
| `J_Rgg62vcwU_16k_0004` | `J_Rgg62vcwU_16k` | `53.12 – 66.28` | 13.16 | 0.334 | 63 | zou aʉmʼtʉso ʼe Noachipa alasʼa ahtu kaebo hocila aptaptaengʉ lacosʼo nano kaebʉ smuhahaʼo ho amʼzocʼni maezo ala aʉmtʉ kaebʉ bona tamo |
| `J_Rgg62vcwU_16k_0005` | `J_Rgg62vcwU_16k` | `66.72 – 80.41` | 13.68 | 0.344 | 59 | aemomou ci macucuma maiʼeno yoskʉ ho nengi ʼemono maica ci meesi ʼeno fafefeiha engocha ʼeno mameoi ta cono pupuzu tena mahahavo ho topeohʉ |
| `J_Rgg62vcwU_16k_0006` | `J_Rgg62vcwU_16k` | `80.77 – 93.65` | 12.88 | 0.319 | 76 | acʉhʉ moʼusnu ta cono peisia ho aiti oʼaʼciso hafa ʼeso Noachipa kua ʉmnʉ ta macocono ʼemoo ho hafa uhta cono ʼemoo tenasi pela acʉha pala acʉhʉ aʉtʼʉcʉ ʼe |
| `J_Rgg62vcwU_16k_0007` | `J_Rgg62vcwU_16k` | `93.79 – 95.93` | 2.14 | 0.380 | 10 | cono ʼemoo ta couatoana |
