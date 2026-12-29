# PolyCH｜聚合物溶液相分離模擬與交互作用參數反推

**相分離何時發生？只有兩張濃度圖，可以推回溶液的交互作用參數嗎？** 這個 Python 專題從聚合物體積分率場出發，量測濃度起伏、區域尺寸和連通性，再用同一組快照比較物理模型與資料驅動方法。應用情境是成膜配方的初步篩選。所有結果都是無因次模擬，尚未用實際薄膜實驗驗證。

![固定色階的四幅濃度場、界面計數與自由能，虛線為界面邊數峰值](docs/evolution.png)

上圖用固定色階呈現相分離。深色是聚合物貧相，黃色是富相。在預設案例中，濃度標準差先於 $10^6t=68$ 越過 0.02，界面邊數到 $10^6t=108$ 才達到 8,820。這兩個時間分別回答「濃度變化何時明顯」及「此門檻附近何時出現最多界面」。

[開發歷程](DEVELOPMENT.md) · [AI 使用與驗證](AI_USAGE.md) · [一頁構想](docs/PROPOSAL.md) · [研究數據解讀](docs/RESEARCH.md) · [離線示例](examples/PolyCH.html)

## 1　直接使用

下載 GitHub 的 ZIP 後先完整解壓。只想查看成品，可以用瀏覽器開啟 `examples/PolyCH.html`。GitHub 線上檢視原始碼時不會執行頁面。離線頁面可以播放濃度場、拖曳時間軸、切換五條曲線、看雙張估計和比較 26 個論文條件。重新求解要使用下面的 Python 指令。

**Windows 快速啟動**　已裝 NumPy 的電腦可雙擊 `run.cmd`。它依序尋找專案的 `.venv`、使用者目錄下的 Anaconda，最後才使用 PATH 上的 Python，執行預設案例並開啟結果。VS Code 請用「開啟資料夾」選取含本 README 的目錄，在 Python 擴充套件選好解譯器後按 F5，選 `PolyCH | Demo`。直接按 Python 的執行按鈕會寫出 HTML 並印出路徑。

**乾淨安裝**　完整研究流程測試環境為 Python 3.11.5、NumPy 1.24.3、SciPy 1.11.1、Numba 0.57.1、Matplotlib 3.7.2。使用 64 位元 Python 3.11 建立虛擬環境，首次安裝需要網路。以下每行在專案根目錄執行。

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py check
.\.venv\Scripts\python.exe main.py demo --open
```

macOS 或 Linux 用 `python3.11 -m venv .venv`，並將上面的 `.\.venv\Scripts\python.exe` 換成 `.venv/bin/python`。以下 `python` 表示選好的環境。一般模擬、掃描、反推和核心測試只需 NumPy。Matplotlib 用來重繪插圖，研究重算需 SciPy 和 Numba。無須 GPU 或網路服務。

| 要做的事 | 在根目錄執行 | 檢查位置 |
|---|---|---|
| 預設模擬與瀏覽結果 | `python main.py demo --open` | `out/PolyCH.html` 與 `out/demo/` |
| 調整組成、χ 與初始擾動 | `python main.py demo --phi 0.45 --chi 4.2 --seed 43 --amplitude 0.005 --out out/case2` | `out/case2/` |
| 八組參數掃描 | `python main.py scan` | `out/scan/scan.csv` 和八個案例資料夾 |
| 從預設案例的第 4、5 號快照反推 | `python main.py inverse --a 4 --b 5` | 先執行預設模擬，終端顯示 4.14434557 |
| 指定其他輸入 | `python main.py inverse --file out/case2/demo/fields.npz --a 2 --b 4` | 索引從 0 開始，需先建立該案例 |
| 重新訓練並比較五種預測與池化方式 | `python main.py benchmark` | `out/benchmark/mae.csv`、`predictions.csv`、`pooling.csv` |
| 固定模型後換一批未用於調整的資料 | `python main.py holdout` | `out/holdout/` |
| 測試數學、存檔及統計 | `python main.py check` | 9 項 unittest |
| 重繪 README 插圖 | `python figures.py` | 先跑預設 demo，寫入 `docs/` |
| 用附帶的量測資料重算研究表格 | `python main.py rebuild` | `out/rebuilt/`，含拓樸檢查 |
| 重新求解六組固定步長 | `python main.py fixed` | `out/resimulated/`，運算量大，建議預留至少 1 GB 可用空間 |

`--n` 可選 32、64、128、256，`--steps` 控制總步數，`--every` 控制儲存間隔。示範版限制 $0.2\le\phi_0\le0.6$、$1\le\chi_{\rm FH}\le5$、$0<A\le0.03$。請為不同實驗指定不同 `--out`，同一路徑重跑會更新結果。`rebuild` 及 `fixed` 另有固定輸出路徑。

`fields.npz` 的 `fields` 是形狀為「幀數 × 高 × 寬」的浮點陣列，`t` 是嚴格遞增的無因次時間，`phi` 是初始平均體積分率。`inverse` 使用前兩者，要求兩張同尺寸、對齊、濃度介於 0 與 1 之間的週期場。不能直接代入彩色 JPG。離線頁面只把顯示用影像量化成 8 位元，反推採原始浮點值。

## 2　方程、變數與數值方法

### 2.1　為什麼微小起伏會長大？

在單位正方形施加週期邊界。$\phi(\mathbf x,t)$ 是聚合物體積分率，溶劑體積分率是 $1-\phi$。$m_p,m_s$ 是兩種成分的相對鏈段數，$\chi_{\rm FH}$ 是 Flory–Huggins 交互作用參數，$\kappa>0$ 懲罰陡峭界面，$M>0$ 為常數遷移率。

$$
f(\phi)=\frac{\phi\ln\phi}{m_p}+\frac{(1-\phi)\ln(1-\phi)}{m_s}+\chi_{\rm FH}\phi(1-\phi)
$$

$$
F=\int_\Omega\left(f+\frac{\kappa}{2}|\nabla\phi|^2\right)dA,\qquad
\mu=\frac{\delta F}{\delta\phi}=f'(\phi)-\kappa\nabla^2\phi,\qquad
\partial_t\phi=M\nabla^2\mu
$$

對數項描述混合熵，正的交互作用參數提高混合的自由能代價。梯度項採 $\kappa/2$ 慣例，對梯度平方微分產生的 2 會消去，分部積分後得到原論文式 (14) 的係數。若從 $\kappa|\nabla\phi|^2$ 出發，需同步調整 $\kappa$ 定義。

$$
\chi_{\rm spin}=\tfrac12\left[\frac1{m_p\phi_0}+\frac1{m_s(1-\phi_0)}\right],\qquad
\omega(q)=Mq^2\big[2(\chi_{\rm FH}-\chi_{\rm spin})-\kappa q^2\big]
$$

$\omega$ 是小振幅傅立葉模態的成長率。預設 $m_p=m_s=M=1$、$\kappa=7.63\times10^{-5}$、$\phi_0=0.40$，算得 $\chi_{\rm spin}=2.08333$。當 $\chi_{\rm FH}=4$ 時，一部分中低波數會成長，高波數則因梯度能而衰減。有限週期網格只容許離散波數，測試時選用確實落在成長帶內的模態。

### 2.2　如何演化而保持質量？

`research/phase.py` 以實數二維 FFT 把 $\nabla^2$ 轉成 $-q^2$。令 $a=\Delta t M q^2$，穩定化係數為 $S\ge0$。快速版本每步更新

$$
\widehat{\phi}^{n+1}=\frac{\widehat{\phi}^{n}-a\widehat{(f'(\phi^n)-S\phi^n)}}{1+a(\kappa q^2+S)}.
$$

零波數的 $a=0$，因此空間平均保持不變。`fast` 用局部曲率估計 $S$，`semi` 令 $S=0$。若提議場超出對數定義域，程式會縮小時間步重試。`implicit` 另用迭代更新非線性項。連續式滿足

$$
\frac{dF}{dt}=-M\int_\Omega|\nabla\mu|^2dA\le0.
$$

這提供能量檢查的依據。輸出中 `rise` 是相鄰紀錄的最大能量差，正值表示需要檢查時間步與解析度。有限次取樣無法保證所有內部步都在下降。

### 2.3　怎麼量測形貌？

用 $I=\mathbf{1}_{\phi\ge\phi_0+0.01}$ 分出富相。`shape` 以相鄰格點的相別是否不同累計水平與垂直界面邊數 $P$。`euler` 以四鄰前景格點、邊與面算 $\chi_E=V-E+F_{\rm cell}$。它是幾何的拓樸量，與熱力學的 $\chi_{\rm FH}$ 用途不同。區域併合和環路生成都可能使 $\chi_E$ 下降。

$$
S_2(r)=\langle I(\mathbf x)I(\mathbf x+\mathbf r)\rangle_{|\mathbf r|=r}
$$

程式將功率譜反轉回空間，按半徑平均，再以第一個局部極小值估算特徵長度 $L$。無可用極小值時輸出 NaN，介面顯示破折號。研究版另對角點採雙線性鞍點判別，因此可與四鄰版本分開比較。

### 2.4　如何從兩張場估計交互作用參數？

固定 $m_p=m_s=1$，給定 $M,\kappa$ 及時間差 $\Delta t$。令 $A,B$ 為前、後兩張快照，$g(A)=\ln[A/(1-A)]$。在無穩定化的單步半隱式離散下，去掉零模後有

$$
X=2a\widehat A,\qquad Y=\widehat B-\widehat A+a\left[\widehat{g(A)}+\kappa q^2\widehat B\right],\qquad
\widehat\chi_{\rm FH}=\frac{\operatorname{Re}\sum_q X_q^*Y_q}{\sum_q|X_q|^2}.
$$

`estimate.invert` 只讀入兩張場、間隔與已知物理係數。均勻場沒有可識別訊號，會主動停止。當兩張圖相隔多步或演化用了穩定化，這個單步公式只有近似意義。

另外使用標準差、平均絕對偏差、相鄰差、富相面積率與 Euler 數做標準化嶺迴歸。小型 CNN 以六個可訓練的 $3\times3$ 週期卷積核、步幅 2、tanh、平方後全域平均及線性輸出估計 $\chi_{\rm FH}$。NumPy 實作反向傳播與 Adam 更新。單張只給後幀，雙張同時給前幀與後幀。

## 3　實際結果與檢查

### 3.1　快速案例與參數掃描

`demo` 採 $128^2$、均勻隨機擾動振幅上限 0.005、種子 42、$\Delta t=2\times10^{-7}$，共 1,200 步，每 20 步輸出。61 幀的平均濃度漂移在本機顯示為 0，總自由能從 0.287007 降至 0.197927。$10^6t=108$ 時 $L=0.02389$，至 240 時約 0.02696。可對照 [逐幀量測](examples/curve.csv)。

| 初始體積分率 | χFH | 首次 σ ≥ 0.02 的時間，10⁶t | P 峰時間，10⁶t |
|---:|---:|---:|---:|
| 0.35 | 3.6 | 132、132 | 196、188 |
| 0.35 | 4.2 | 64、64 | 100、92 |
| 0.45 | 3.6 | 104、104 | 164、172 |
| 0.45 | 4.2 | 52、52 | 80、88 |

每列依種子 42、43 排列。[八組完整記錄](examples/scan.csv) 顯示，提高 χFH 時這兩種配方都提早達到濃度門檻。這與線性成長率提高一致。

### 3.2　反推的誤差有多大？

基準使用 $32^2$ 的早期合成場，先演化 60 步。訓練用 χ = 3.0、3.4、3.8、4.2、4.6 搭配種子 10–15，測試用 χ = 3.2、3.6、4.0、4.4 與種子 71–74。每個雜訊及間隔條件各有 30 個訓練例和 16 個測試例。表中為 $\mathrm{MAE}=\sum_i|\hat\chi_i-\chi_i|/N$。

| 間隔步數 | 高斯雜訊標準差 | 物理雙張 | 嶺迴歸單張 | 嶺迴歸雙張 | CNN 單張 | CNN 雙張 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 1.74 × 10⁻¹³ | 0.0490 | 0.0424 | 0.3499 | 0.2669 |
| 1 | 0.0001 | 0.2922 | 0.0499 | 0.0439 | 0.3623 | 0.3156 |
| 10 | 0 | 0.0637 | 0.0501 | 0.0581 | 0.2842 | 0.2115 |
| 10 | 0.0001 | 0.0595 | 0.0462 | 0.0502 | 0.2855 | 0.2008 |

**如何解讀。** 無雜訊單步的極低誤差來自生成與反推使用相同離散式，屬於公式一致性測試。加入微量雜訊後，前後差值會受到放大。增加間隔可改善訊噪比，也會增加單步近似偏差。小樣本中嶺迴歸優於 CNN，加入前幀對嶺迴歸並非總有幫助。模型探索期間看過同一測試集，因此表格只能作探索性比較。[每筆預測](examples/predictions.csv) · [平均誤差](examples/mae.csv)

**最後保留集。** 固定上述模型及訓練設定後，另用 χ = 3.15、3.55、3.95、4.35 和種子 201–204 重新生成資料，未據此再調整模型。這批資料檢查同模型內插，尚未測試真實顯微影像。

| 間隔步數 | 雜訊標準差 | 物理雙張 | 嶺迴歸單張 | 嶺迴歸雙張 | CNN 單張 | CNN 雙張 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 1.32 × 10⁻¹³ | 0.0879 | 0.0796 | 0.1904 | 0.1553 |
| 1 | 0.0001 | 0.2102 | 0.0893 | 0.0790 | 0.1914 | 0.1815 |
| 10 | 0 | 0.0596 | 0.0848 | 0.0790 | 0.1485 | 0.1441 |
| 10 | 0.0001 | 0.0514 | 0.0861 | 0.0827 | 0.1366 | 0.1097 |

在這組有雜訊的案例，間隔一步時嶺迴歸雙張誤差較低，十步時物理反推誤差較低。各條件重用同一組種子，有效獨立樣本數小，不宜從這兩個時距推出最佳間隔。[保留集預測](examples/holdout/predictions.csv) · [保留集誤差](examples/holdout/mae.csv)

### 3.3　論文重現與研究延伸

![26 組相對原圖有號時間誤差，低於零代表預測較早](docs/comparison.png)

上圖採 $256^2$、高斯擾動標準差 0.005、兩個種子，對照原論文 Fig. 5a 的讀圖值。22 個參數組合實際求解，另 4 個常數遷移率由 $Mt$ 縮放。Euler 峰、界面邊數峰、能量加權界面增長峰的時間 MAPE 分別為 **56.02%、11.34%、10.54%**。把舊種子也納入並去掉四個縮放點，後兩者成為 **11.22%、11.40%**。這個排名反轉提醒我們，不能用同一批讀圖答案挑選每個條件的最佳公式。[推導、固定步長和失敗案例](docs/RESEARCH.md)

## 4　程式架構與驗證方法

| 模組 | 關鍵函式 | 對應的原理或資料流 |
|---|---|---|
| `main.py` | `arguments`、`main` | 檢查輸入，分派模擬、反推、測試和重算 |
| `research/phase.py` | `Physics.df`、`CH._trial`、`CH._safe` | 化學勢、FFT 更新、縮步與能量檢查 |
| `experiment.py` | `simulate`、`shape`、`sweep`、`export` | 產生濃度場，按固定間隔量測並存檔 |
| `research/morphology.py` | `euler`、`s2`、`first_minimum` | 週期拓樸、功率譜和徑向平均 |
| `estimate.py` | `invert`、`features`、`ridge`、`cnn` | 物理投影、形貌迴歸、單張與雙張神經網路 |
| `viewer.py`、`viewer.html.in` | `render`、`paint`、`update` | 將實際結果及比較資料包成單檔，瀏覽器只負責顯示 |
| `research/replay.py` | `prepare`、`replay` | 在暫存副本重算早期量測、界面能、Betti 數和誤差表 |
| `tests/test_lab.py` | `Laboratory` | 有限差分驗證導數、單模態穩定性、質量守恆、拓樸、雙張反推、統計及存取 |

`python main.py check` 全部通過才會顯示 OK。若有 Node.js，執行 `node tests/verify_viewer.js` 能以模擬的頁面元件檢查預設輸出中 26 個條件、7 個判準及 5 種曲線的數值更新。這個測試不檢查瀏覽器排版。

**排錯。** `ModuleNotFoundError` 常見原因是執行與安裝套件使用不同 Python。先執行 `python -c "import sys; print(sys.executable)"`，再對同一個直譯器執行 `python -m pip install -r requirements.txt`。Windows 可先試 `.\run.cmd check`。看不到時間峰時，檢查場是否穩定，以及輸出時間窗是否完整；不要硬把最後一幀當成峰值。

## 5　資料來源與使用範圍

1. [Lin, Chen & Yu (2023), Polymers 15, 4711](https://doi.org/10.3390/polym15244711)。主要模型、式 (14)–(19)、Fig. 2–5 與論文判準。論文採 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。`research/reference` 是專題先前從圖面擷取、解碼及數位化的衍生資料，含近似濃度與座標。讀圖誤差有別於作者實驗不確定度。
2. [Zhang 等，原文文獻 49](https://doi.org/10.1039/C9RA01118H) 與 [Cahn & Hilliard，文獻 50](https://doi.org/10.1063/1.1744102)。用於相區形貌與梯度自由能的物理背景。
3. [König、Ronsin 與 Harting，文獻 51](https://doi.org/10.1039/D1CP03229A) 與 [Inguva 等，文獻 52](https://doi.org/10.1039/D1SM00272D)。用於共存組成判準與化學勢近似的比較。
4. [QuantImPy，文獻 63](https://boeleman.github.io/quantimpy/source/quantimpy.minkowski.html)、[Modica 的相界面能估計](https://math.jhu.edu/~js/Math742/modica.phase.pdf)、[Newman 與 Ziff 的週期繞行方法](https://doi.org/10.1103/PhysRevLett.85.4104)。分別支援幾何量區分、能量不等式及貫通檢查。
5. [NumPy FFT](https://numpy.org/doc/stable/reference/routines.fft.html)、[SciPy](https://docs.scipy.org/doc/scipy/)、[Numba](https://numba.readthedocs.io/)、[Matplotlib](https://matplotlib.org/stable/)、[Adam](https://arxiv.org/abs/1412.6980)。程式沿用本專題歷次版本，改寫範圍與 AI 協作見開發紀錄。
