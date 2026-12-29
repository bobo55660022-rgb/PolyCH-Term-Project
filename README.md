# PolyCH｜高分子溶液相分離模擬與參數反推

**同一杯溶液，什麼時候開始分相？** 在預設案例中，當整體濃度起伏達到門檻時，富相的 Euler 示性數已經從峰值回落。再過 200 個模擬步，界面邊數才達到最高點。PolyCH 用 Python 把這些事件放回同一條時間軸，並測試只看兩張濃度圖能否推回高分子與溶劑的交互作用參數。

![預設模擬的初始場、濃度起伏達標、界面邊數峰與結束時的高分子體積分率](docs/evolution.png)

**圖 1　同一配方的四個時刻。** 圖上時間為 10<sup>6</sup>t。深藍表示高分子較少，黃表示高分子較多。四圖共用 0 到 1 的色階，所以第一張的微小起伏幾乎看不見。最後一張已出現由高分子富相組成的短條與小島。

[安裝與操作](#3-安裝與使用方式) · [全部結果圖](#4-執行成果展示) · [程式架構](#5-程式架構說明) · [開發歷程](DEVELOPMENT.md) · [AI 使用紀錄](AI_USAGE.md) · [研究附錄](docs/RESEARCH.md) · [一頁構想](docs/PROPOSAL.md)

## 1 程式功能與目的

製備高分子薄膜時，組成與相容性會影響富相、貧相形成的速度及形狀。若想在實驗前初步比較配方，需要能在**相同起始條件**下重做模擬，也需要知道每個指標代表的物理事件。這份專題以二維、無因次的週期系統處理三個問題。

| 想解決的問題 | 程式如何做 | 可以檢查的結果 |
|---|---|---|
| 改變配方會讓分相提早嗎？ | 固定亂數種子，求解濃度隨時間的變化，再掃描兩種組成、兩種交互作用強度與兩個種子 | 八組濃度圖、濃度門檻時間、界面邊數峰值時間 |
| 看見小島、網路、孔洞時，怎麼量化？ | 每張圖同步量測濃度起伏、自由能、界面邊數、Euler 示性數與特徵長度 | 可播放的離線頁面、五條時間曲線與逐幀 CSV |
| 只看濃度圖，能推回材料參數嗎？ | 用兩張浮點濃度場解最小平方問題，並比較單張與雙張的嶺迴歸及卷積神經網路 | 每筆真值、估計值、雜訊與時間間隔對誤差的影響 |

**使用範圍。** 模擬假設等溫、常數遷移率，沒有流場、溶劑揮發或基板效應。時間尚未換算為秒，長度以計算區域邊長為單位。以下數據適合比較模型內的趨勢，真實薄膜製程仍需實驗校準。

| 三種工作尺度 | 資料與用途 | 解讀限制 |
|---|---|---|
| 128 × 128 示範 | `demo` 和 `scan` 由均勻亂數擾動開始，觀察相分離與量測時間 | 峰值受存檔間距和二值化門檻影響 |
| 32 × 32 反推測試 | `benchmark` 和 `holdout` 使用已知參數生成的早期濃度場 | 用於檢查公式與雜訊敏感度，尚未測試顯微影像 |
| 256 × 256 論文對照 | 另批高斯擾動的研究量測，與文獻 [1] 圖 5a 的 26 個讀圖值比對 | 22 組直接求解，4 組由固定遷移率的時間縮放得到 |

## 2 主要原理與理論依據

### 2.1 為什麼同一種溶液有時混合、有時分相？

在單位正方形 Ω 上，左右和上下邊界相接。每個格點記錄一個高分子體積分率，溶劑體積分率為 1 − φ。以下採用文獻 [1] 的 Flory–Huggins 混合模型與 Cahn–Hilliard 動力學。

| 符號 | 意義 | 示範值或單位 |
|---|---|---|
| φ(x,y,t)、φ<sub>0</sub> | 位置 (x,y) 在時間 t 的體積分率、初始空間平均 | 0 < φ < 1，平均 0.40 |
| m<sub>p</sub>、m<sub>s</sub> | 高分子與溶劑的相對鏈段數 | 示範兩者皆為 1，研究版另改變前者 |
| χ<sub>FH</sub> | Flory–Huggins 交互作用參數，以下公式簡寫為 χ | 4.0，無因次 |
| κ、M | 濃度梯度的能量係數、組成遷移率 | 0.0000763、1 |
| f、F、μ | 局部混合自由能密度、全域自由能、交換化學勢 | 均採模型的無因次尺度 |
| n、Δt、q | 每邊格點數、單一時間步、波向量的長度 | 128、2 × 10<sup>−7</sup>、每單位長度的角波數 |

`Physics.density` 計算混合自由能密度，`Physics.df` 對體積分率微分。前兩個對數項代表混合熵的貢獻。當 χ 為正時，最後一項提高兩種成分混合的自由能。

```math
f(\phi)=\frac{\phi\ln\phi}{m_p}+\frac{(1-\phi)\ln(1-\phi)}{m_s}+\chi\phi(1-\phi)
```

```math
f'(\phi)=\frac{\ln\phi+1}{m_p}-\frac{\ln(1-\phi)+1}{m_s}+\chi(1-2\phi)
```

對均勻組成再微分一次。當曲率為負，小幅改變局部濃度就能降低混合自由能。令曲率為零，得到**指定組成下的失穩邊界** χ<sub>spin</sub>。

```math
f''(\phi_0)=\frac{1}{m_p\phi_0}+\frac{1}{m_s(1-\phi_0)}-2\chi=2(\chi_{\mathrm{spin}}-\chi)
```

代入 0.40 得 χ<sub>spin</sub> = (1/0.40 + 1/0.60)/2 = **2.08333**。因此 χ = 1.9 和 χ = 4 分處失穩邊界兩側。第 4.2 節用同一張初始場檢驗這個預測。

### 2.2 界面從何而來，為何能量下降但總量不變？

系統除了混合自由能，還要付出形成陡峭濃度梯度的代價。∇ 是空間梯度，∇² 是拉普拉斯算子。取 F 對濃度場的變分，得到推動擴散的化學勢 μ。

```math
F[\phi]=\int_\Omega \left[f(\phi)+\frac{\kappa}{2}|\nabla\phi|^2\right]dA
```

```math
\mu=\frac{\delta F}{\delta\phi}=f'(\phi)-\kappa\nabla^2\phi
```

**κ 為何要除以 2？** 梯度平方微分會產生係數 2，分部積分再帶出負號。這裡採 κ/2 的定義，使化學勢與文獻 [1] 式 (14) 及程式一致。若自由能中直接寫 κ 乘梯度平方，沿用同一數值會讓化學勢的梯度項大一倍。

通量沿化學勢下降的方向流動。將通量代入局部守恆式，再利用 M 為常數，就得到四階的 Cahn–Hilliard 方程。

```math
\mathbf{J}=-M\nabla\mu,\qquad \frac{\partial\phi}{\partial t}=-\nabla\cdot\mathbf{J}=M\nabla^2\mu
```

週期邊界的通量成對抵消。把演化式在空間積分可得質量守恆，先乘 μ 再分部積分則得到自由能耗散。

```math
\frac{d}{dt}\int_\Omega\phi\,dA=0,\qquad \frac{dF}{dt}=-M\int_\Omega|\nabla\mu|^2\,dA\leq0
```

這給了兩個可測試的條件。`drift` 是各存檔時刻的平均體積分率相對初值的最大絕對偏差。`rise` 是相鄰存檔之間最大的自由能差，正值代表至少有一段上升。只檢查存檔時刻，無法保證每一個內部步都下降。

### 2.3 Python 怎麼解這個方程？

在週期網格上，二維傅立葉轉換把 ∇² 變成乘上 −q²。單位正方形的波向量為 2π(k<sub>x</sub>, k<sub>y</sub>)，其中兩個 k 都是整數。將濃度寫成平均值加微小擾動，保留一次項，波數 q 的振幅便近似按 exp(ωt) 改變。

```math
\omega(q)=Mq^2[2(\chi-\chi_{\mathrm{spin}})-\kappa q^2]
```

ω > 0 的波會放大，高波數會受梯度能抑制。當 χ 超過失穩邊界時，令成長率對 q² 的導數為零，可得最快成長波與其振幅放大 e 倍所需的時間 τ。有限網格只容許離散波數。

```math
q_*^2=\frac{\chi-\chi_{\mathrm{spin}}}{\kappa},\qquad
\tau=\frac{\kappa}{M(\chi-\chi_{\mathrm{spin}})^2}
```

真正演化時保留完整對數項。令 u 為本步的場、v 為下一步的試算值、帽號為二維傅立葉轉換、a = Δt Mq²。`CH._trial` 在實空間算化學勢的非線性部分，在頻域更新每個模態。

```math
\widehat{v}_{\mathrm{new}}=\frac{\widehat{u}-a\,\widehat{f'(v)-Sv}}{1+a(\kappa q^2+S)}
```

| 求解模式 | 如何處理非線性項與穩定化係數 S | 在哪裡使用 |
|---|---|---|
| `fast` | 以 v = u 做一次更新。依濃度範圍端點的自由能曲率選非負 S | 快速示範與參數掃描 |
| `semi` | 令 S = 0，混合項取舊場，梯度項取新場 | 反推基準可逐項還原的離散式 |
| `implicit` | 更新 v 至相鄰迭代差及原方程的預處理殘差都通過容許值，收斂後 S 項抵消 | `CH` 的非線性隱式模式。固定步長研究另有專用求解器 |

零波數時 a = 0，所以上式保留平均值。若試算濃度超出開區間 (0,1) 或迭代未收斂，`CH._safe` 會用兩個半步重試，避免直接裁切濃度破壞質量守恆。細分達上限仍失敗時會明確回報錯誤。

### 2.4 同一張圖如何量出五個物理量？

令 I 為富相指示函數。示範中 φ ≥ φ<sub>0</sub> + 0.01 時 I = 1，其他位置為 0。尖括號代表空間平均。下表對應離線頁面可切換的五條曲線。

| 指標 | 程式中的定義 | 能回答的問題 |
|---|---|---|
| σ，`sigma` | φ 相對空間平均的均方根偏差 | 濃度起伏有多強？ |
| F，`F` | 局部混合能與梯度能的空間積分 | 組成重新分布後總能量是否下降？ |
| P，`edges` | 水平及垂直方向跨過閾值的格邊總數，包含週期接縫 | 有多少相鄰格點屬於不同相？ |
| χ<sub>E</sub>，`euler` | 前景頂點 V 減去連邊 E，另加完整方格數 C | 富相的連通與孔洞如何改變？ |
| L，`length` | 二點自相關曲線第一個內部極小值的位置 | 相區的典型空間距離如何變化？ |

```math
\sigma=\sqrt{\langle(\phi-\langle\phi\rangle)^2\rangle},\qquad
P=\sum_{i,j}\big(|I_{i,j}-I_{i+1,j}|+|I_{i,j}-I_{i,j+1}|\big)
```

```math
\chi_E=V-E+C,\qquad S_2(r)=\langle I(\mathbf{x})I(\mathbf{x}+\mathbf{r})\rangle_{|\mathbf{r}|=r}
```

- **界面與拓樸。** 相鄰的兩個前景格點才連邊，只有對角接觸時分開計算。四個前景格點組成一個 2 × 2 區塊才計一個面。普通實心島的 χ<sub>E</sub> 為 1，挖出一個孔洞後為 0。旋轉可以改變 P 而不改變 χ<sub>E</sub>。P 受網格方向及解析度影響。
- **特徵長度。** `s2` 對 I 做 FFT，將功率譜反轉換並除以格點總數，再對相同半徑的位移取平均。`first_minimum` 對正規化曲線 S<sub>2</sub>(r)/S<sub>2</sub>(0) 的首個谷底做三點拋物線插值。沒有前景或有效谷底時，CSV 存 `NaN`，畫面顯示破折號。
- **時間判準。** `onset` 是第一次 σ ≥ 0.02 的存檔時刻，`peak` 取 P 最大值首次出現的時刻。若最大值落在第一或最後一幀，就沒有完整觀察到峰，程式回傳 `None`。這兩個門檻是示範的操作定義。

### 2.5 怎麼用自由能判斷界面建立最快的時刻？

研究版另外測試對濃度差加權的方法。取混合自由能曲線在兩個共存組成之間的公切線 ℓ，令 W = f − ℓ。W 代表局部組成相對兩相共存狀態多出的自由能。以下 u<sub>−</sub> 為低濃度共存組成。

```math
\Psi(u)=\int_{u_-}^{u}\sqrt{2\kappa W(s)}\,ds,\qquad
\Gamma=\int_\Omega|\nabla\Psi(\phi)|\,dA
```

`interface13.weighted` 對 Ψ 使用兩個軸向及兩個對角方向的鄰格差。對角距離是軸向的 √2 倍，故對角差除以 √2。這個四方向近似記為 Γ<sub>C</sub>。

```math
\Gamma_C=\frac{\pi}{8n}\left(\sum_{\mathrm{axis}}|\Delta\Psi|+
\frac{1}{\sqrt{2}}\sum_{\mathrm{diag}}|\Delta\Psi|\right)
```

```math
t_\gamma=\arg\max_t\frac{d\Gamma_C}{dt},\qquad Q=-\frac{dF}{dt}=M\int_\Omega|\nabla\mu|^2\,dA
```

t<sub>γ</sub> 取界面量**增加最快**的時間，Q 峰代表整個系統**能量下降最快**的時間。另以 H 記富、貧兩相連通分量在濃度門檻掃描中的有限存活區間總長，並按共存濃度差正規化。比較 H 增長峰、t<sub>γ</sub> 和 Q 峰，可檢查網路重組、界面形成和能量耗散的先後。界面時間判準為本專題延伸假說，推導與反例見[研究附錄](docs/RESEARCH.md)。

### 2.6 從兩張濃度場反推交互作用參數

取 m<sub>p</sub> = m<sub>s</sub> = 1，已知 M、κ 和兩幀的時間差 ΔT。令 A 與 B 分別是前後濃度場。由第 2.1 節，混合自由能的導數可分成已知的對數部分和含 χ 的線性部分。

```math
g(A)=\ln\left(\frac{A}{1-A}\right),\qquad f'(A)=g(A)+\chi(1-2A)
```

對 `semi` 的單步更新取 Δt = ΔT，對每個非零波數設定 a<sub>q</sub> = ΔT Mq²。常數項只出現在零模，無法提供 χ 的資訊。將含 χ 的項移到右側，得到 Y<sub>q</sub> = χ X<sub>q</sub>。

```math
X_q=2a_q\widehat{A}_q,\qquad
Y_q=\widehat{B}_q-\widehat{A}_q+a_q\left(\widehat{g(A)}_q+\kappa q^2\widehat{B}_q\right)
```

所有波數應該對應同一個實數 χ。因此最小化各模態殘差的平方和，得到下式。橫線代表複數共軛，Re 取實部。

```math
\widehat{\chi}=\frac{\mathrm{Re}\left(\sum_{q\ne0}\overline{X_q}Y_q\right)}{\sum_{q\ne0}|X_q|^2}
```

`estimate.invert` 用 `np.vdot` 計算分子和分母，只讀濃度場、時間差與已知係數。分母低於 10<sup>−24</sup> 時會停止，因為均勻場缺少可識別的非零模態。若兩幀相隔多步，期間的非線性項也在變化，直接把整段當成一步只得到近似值。

### 2.7 如何公平比較物理式、嶺迴歸和 CNN？

單張模型只看後幀 B，雙張模型同時看 A、B。每組測試都用相同的真值及種子。物理式直接計算，其餘兩種模型以訓練資料估計權重。

**嶺迴歸。** 每幀取五項特徵，分別是濃度標準差、相對 0.4 的平均絕對偏差、沿第一個空間軸的平均絕對鄰差、超過 0.402 的面積率與該門檻的 Euler 示性數。早期反推使用的門檻比示範低。用訓練集的平均與標準差產生特徵矩陣 Z，y 為訓練真值，I 為單位矩陣。正則化項限制權重過大。

```math
(Z^{\mathrm{T}}Z+0.1I)w=Z^{\mathrm{T}}(y-\bar y),\qquad \widehat{\chi}=\bar y+z^{\mathrm{T}}w
```

**小型卷積神經網路。** 將輸入減去 0.4，再除以訓練影像的整體標準差。`patches` 以步幅 2 擷取週期 3 × 3 鄰域。六個濾波器各自對每個局部向量 p<sub>j</sub> 做線性組合與 tanh 轉換。對每個濾波器的 K 個位置取平方平均，再由線性層輸出。W、b 是濾波器權重與偏置，c、d 是輸出層權重與偏置。

```math
h_j=\tanh(W^{\mathrm{T}}p_j+b),\qquad z_k=\frac{1}{K}\sum_{j=1}^K h_{jk}^2,\qquad
\widehat{\chi}=c^{\mathrm{T}}z+d
```

平方後再平均可避免正負反應互相抵消。程式也保留直接平均的對照組。訓練以均方誤差反向傳播，採 Adam 更新 150 輪，學習率 0.025。結果用 N 筆測試的平均絕對誤差 MAE 報告，單位與 χ 相同。文獻中的 PINN 另有物理方程殘差與訓練需求，暫停原因見[開發歷程](DEVELOPMENT.md)。

```math
\mathrm{MAE}=\frac{1}{N}\sum_{i=1}^{N}|\widehat{\chi}_i-\chi_i|
```

## 3 安裝與使用方式

### 3.1 不執行 Python 先看結果

1. 從 [GitHub 專案](https://github.com/bobo55660022-rgb/PolyCH-Term-Project) 選 **Code → Download ZIP**，完整解壓縮。也可以直接[下載 main 分支](https://github.com/bobo55660022-rgb/PolyCH-Term-Project/archive/refs/heads/main.zip)。
2. 在自己的電腦用瀏覽器開啟 [examples/PolyCH.html](examples/PolyCH.html)。GitHub 檔案頁只顯示檔案內容，需下載後開啟才能操作。
3. 按「播放」或拖曳時間軸，切換「時間曲線」。畫面從 1 開始計數，程式索引從 0 開始。滑到 **28 / 61**（索引 27），選「界面邊數 P」，應看到時間 108 和邊數 8,820。
4. 在 **6 / 61**（索引 5）看雙張估計，程式使用第 4 與第 5 號快照。第一幀沒有前一張圖，所以無法估計。
5. 在「26 組論文條件對照」選取不同條件。這一區讀取獨立的研究資料。頁面內的誤差表也來自預存的基準測試，改動時間軸只更新當前模擬與相鄰幀的估計。

### 3.2 建立執行環境

本機實測為 Windows、64 位元 Python 3.11.5。建議使用 Python 3.11 的虛擬環境。首次安裝套件需網路，完成後可在 CPU 離線運算。

| 必要套件與測試版本 | 用途 |
|---|---|
| NumPy 1.24.3 | 濃度陣列、FFT、線性代數、反向傳播與核心測試 |
| Matplotlib 3.7.2 | 由數值輸出重繪本頁九張圖 |
| SciPy 1.11.1、Numba 0.57.1 | 研究版積分、求根和加速拓樸計算 |
| Node.js，可選 | 執行離線頁面的資料切換測試，不影響一般操作 |

在 VS Code 用「開啟資料夾」開啟含 `main.py` 的專案根目錄。於 PowerShell 逐行執行以下指令，無須啟用環境或更改執行原則。

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py check
.\.venv\Scripts\python.exe main.py demo --open
```

macOS 或 Linux 可用 `python3.11 -m venv .venv`，把上方的 `.\.venv\Scripts\python.exe` 換成 `.venv/bin/python`。後文的 `python` 都代表已安裝套件的解譯器。

- **VS Code** 安裝 Python 和 Python Debugger 擴充套件，執行 `Python: Select Interpreter` 選取專案的 `.venv`。按 F5 選 `PolyCH | Demo` 啟動，或選 `PolyCH | Unit tests` 測試。
- **Windows 快速啟動** 雙擊 [run.cmd](run.cmd)。程式依序尋找專案的虛擬環境、使用者目錄下的 Anaconda 和 PATH 上的 Python。
- **命令列** 直接執行 `python main.py` 會產生 HTML 並印出路徑。加上 `demo --open` 會自動開啟瀏覽器。

### 3.3 從模擬到重畫全部圖

以下順序會準備繪圖需要的資料。最後一行會重新生成 `docs/` 的九張 PNG，包括自動求解 χ = 1.9 的對照組及讀取已附的 26 組研究量測。

```bash
python main.py demo --open
python main.py inverse --a 4 --b 5
python main.py scan
python main.py benchmark
python main.py holdout
python figures.py
```

| 模式 | 輸入與操作 | 主要輸出 |
|---|---|---|
| `demo` | 指定配方與輸出頻率，或沿用預設值 | `out/PolyCH.html`、`out/demo/curve.csv`、`summary.csv`、`fields.npz` |
| `inverse` | 讀取上次示範的兩個快照，索引從 0 算起，須先有前幀再有後幀 | 終端機印出估計值 |
| `scan` | 自動求解八組固定組合 | `out/scan/scan.csv` 及八個含完整快照的子目錄 |
| `benchmark`、`holdout` | 分別比較探索集與保留集，重新訓練資料模型 | 各模式的 `out/` 子目錄內有 `mae.csv`、`predictions.csv`、`pooling.csv` |
| `check` | 執行核心測試 | 九項測試結果，全部通過時顯示 `OK` |
| `rebuild` | 從 `research/measurements.zip` 重算統計，無須重新演化六條長軌跡 | `out/rebuilt/` 的 34 份分析表 |
| `fixed` | 重新求解六條固定步長軌跡再分析，計算時間較長，建議預留至少 1 GB | `out/resimulated/` |

**換配方並保留預設結果。** 在終端執行下例。`--out` 指向新的實驗目錄，可避免覆蓋原有資料。`--file` 可明確指定反推使用的檔案。

```bash
python main.py demo --phi 0.45 --chi 4.2 --seed 43 --n 128 --steps 1200 --every 20 --amplitude 0.005 --out out/case2 --open
python main.py inverse --file out/case2/demo/fields.npz --a 2 --b 4
```

| 示範參數 | 預設 | 可用值及影響 |
|---|---:|---|
| `--phi`、`--chi` | 0.40、4.0 | 初始平均體積分率 0.2 至 0.6，交互作用參數 1 至 5 |
| `--n` | 128 | 32、64、128、256，越大可解析越細的空間變化 |
| `--seed`、`--amplitude` | 42、0.005 | 非負整數種子，擾動振幅大於 0 且不超過 0.03 |
| `--steps`、`--every` | 1200、20 | 正整數，分別代表總步數及每幾步存一張，初始與最終場都保存 |

`--out` 適用於示範、掃描、反推和兩種模型比較。若四組繪圖資料皆寫入 `out/trial`，可用 `python figures.py --source out/trial --dest out/plots` 在別處重畫，示範參數需維持預設。`rebuild`、`fixed` 使用各自的固定目錄。

### 3.4 如何讀檔與排錯

`fields.npz` 保存未量化的浮點濃度。`fields` 的維度依序為幀、y、x。`t` 為時間陣列。`curve.csv` 每列對應一幀，另記錄最低、最高濃度與累積細分次數。以下程式可在根目錄另存為 Python 檔執行，確認反推用的是哪兩張圖。

```python
import numpy as np
from estimate import invert

with np.load("out/demo/fields.npz", allow_pickle=False) as data:
    fields, times = data["fields"], data["t"]
    print(fields.shape)                  # (61, 128, 128)
    print(times[[4, 5]] * 1e6)           # [16. 20.]
    chi = invert(fields[4], fields[5], times[5] - times[4])
    print(round(chi, 8))                 # 4.14434557
```

| 遇到的現象 | 如何處理 |
|---|---|
| `ModuleNotFoundError` | 用 `python -m pip --version` 檢查套件路徑，改用同一個 `.venv` 的 Python 安裝與執行 |
| 找不到 `fields.npz` 或索引超界 | 先跑 `demo`，確認路徑和幀數。1200 步、每 20 步存檔只能選第 0 至 60 號快照 |
| `uniform field or no informative modes` | 檢查場是否均勻。輸入須為同尺寸、對齊、值在 (0,1) 的週期濃度矩陣，彩色 JPG 或畫面截圖須先經物理校準 |
| `peak` 是 `None` 或 L 缺值 | 先看失穩邊界與曲線。若峰仍在時間窗外，可增加 `--steps`，若取樣太疏可減小 `--every` |

## 4 執行成果展示

本頁九張圖由 [figures.py](figures.py) 直接讀取數值或呼叫求解器繪製。圖 1 在頁首。圖上的時間標籤 108 表示 t = 108 × 10<sup>−6</sup>。所有影像均可點開放大。

### 4.1 預設模擬的 61 幀與五條時間曲線

本機執行 `demo` 後，終端機輸出如下，略去個人電腦的檔案路徑。

```text
n=128 phi0=0.4 chi=4.0 seed=42
mass drift=0 max deltaF=-1.11e-06
onset (sigma>=0.02): 6.8e-05 edge peak: 0.000108
```

![五條實際量測曲線與界面邊數達峰、末幀的徑向自相關](docs/curves.png)

**圖 2　同一時刻下的五個指標。** A 至 E 中綠虛線標示濃度起伏達標，藍虛線標示界面邊數峰。右下圖 F 的虛線標出兩條自相關曲線經插值估出的第一個谷底。E 的起始空段代表當時還沒有可用的 L。

| 事件 | 幀號 | 步數 | 10<sup>6</sup>t | σ | F | P | χ<sub>E</sub> | L |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 初始擾動 | 0 | 0 | 0 | 0.00288 | 0.287007 | 0 | 0 | 缺值 |
| Euler 示性數最高 | 13 | 260 | 52 | 0.01028 | 0.286887 | 5,462 | 511 | 0.02396 |
| 首次 σ ≥ 0.02 | 17 | 340 | 68 | 0.02047 | 0.286585 | 7,748 | 408 | 0.02394 |
| 界面邊數最多 | 27 | 540 | 108 | 0.11420 | 0.274984 | 8,820 | 178 | 0.02389 |
| 最後一幀 | 60 | 1200 | 240 | 0.34341 | 0.197927 | 7,464 | 262 | 0.02696 |

**為什麼是三個時間？** 52 到 108 之間，Euler 示性數由 511 降到 178，界面邊數卻由 5,462 上升至 8,820。許多孤立區域可以一邊連接，一邊形成更長的邊界。108 以後 P 下降而 L 增加，與區域逐漸粗化的解釋一致。單看 Euler 數仍無法分辨連接與孔洞各貢獻多少。

**數值檢查。** 61 幀的平均濃度最大漂移在本機顯示為 0，所有相鄰存檔的自由能差皆為負。第 1,200 步的濃度範圍約為 0.01574 至 0.98885，累計細分次數為 0。可下載[逐幀數值](examples/curve.csv)重新計算。

<details>
<summary>圖 3　展開全部 61 幀原始模擬結果，每格相隔 20 步</summary>

![全部快照由左至右、由上至下排列，時間從 0 到 240，固定色階 0 至 1](docs/frames.png)

每格上方標示 10<sup>6</sup>t。第 0 幀到第 60 幀都取自實際存檔，沒有在兩幀之間補圖。[開啟完整大圖](docs/frames.png)

</details>

### 4.2 只改交互作用參數，結果符合失穩預測嗎？

![固定初始擾動後比較低於和高於失穩邊界的最終形貌與標準差](docs/stability.png)

**圖 4　穩定與失穩的對照。** 執行 `python main.py demo --chi 1.9 --out out/stable`。兩組起始矩陣完全相同，σ 都是 0.002877。右圖採對數縱軸，便於比較小振幅。

| χ<sub>FH</sub> | 第 2.1 節的預測 | 最後的 σ | 首次達標與 P 峰 |
|---:|---|---:|---|
| 1.9 | 小擾動衰減 | 0.000345 | 兩者都沒有觀察到 |
| 4.0 | 一部分波數會成長 | 0.343406 | 68、108 |

χ = 4 的曲線起初也短暫下降，因為隨機初始場同時含有快速衰減的高頻成分。隨後成長模態占優勢，兩組走勢才明顯分開。

### 4.3 八組配方與種子掃描

![高分子初始比例 0.35、0.45，交互作用參數 3.6、4.2 與種子 42、43 的八組末幀](docs/scan.png)

**圖 5　相同結束時間的八組濃度場。** 每欄固定一組配方，上下兩列只換亂數種子。圖中 P peak 是邊數達峰的時間。下表每格依種子 42、43 排列。

| φ<sub>0</sub> | χ<sub>FH</sub> | 首次 σ ≥ 0.02 的時間 | P 峰時間 |
|---:|---:|---:|---:|
| 0.35 | 3.6 | 132、132 | 196、188 |
| 0.35 | 4.2 | 64、64 | 100、92 |
| 0.45 | 3.6 | 104、104 | 164、172 |
| 0.45 | 4.2 | 52、52 | 80、88 |

以 φ<sub>0</sub> = 0.35 為例，χ 增加後，首次達標時間由 132 提早至 64，與成長率提高的預測一致。兩個種子的達標時間相同，但界面達峰時間相差 8，等於兩次存檔間隔。[檢查八組完整結果](examples/scan.csv)

### 4.4 兩張圖反推得到多少？

![第 4、5 號濃度場及放大一千倍的帶號濃度差，下面是所有 60 對相鄰快照的估計](docs/inverse.png)

**圖 6　反推的輸入、濃度差與估計值。** 左上兩圖共用 0.389 到 0.411 的放大色階。右圖把後幀減去前幀後乘上 1,000，紅色代表局部濃度上升，藍色代表下降。下方曲線每一點都重新代入一對相鄰快照，橫軸標記後幀時間。

```text
Estimated chi_FH = 4.14434557  (two-frame approximation)
```

第 4、5 號快照分別是第 80、100 步，時間差 4 × 10<sup>−6</sup>。估計值相對輸入 4 偏高 **3.61%**。這是把 20 次 `fast` 更新合成一次 `semi` 更新的近似。曲線顯示相同材料在不同時間取樣也會得到不同估計，因此要在已知真值下分開測試時間間隔與雜訊。

### 4.5 一張與兩張圖，哪一種預測較可靠？

`samples` 先用 `semi` 演化 60 步取得 A，再過 1 或 10 步取得 B。對兩幀加入標準差為 0 或 0.0001 的高斯雜訊。各條件分別訓練和測試，真值不作為估計器的輸入特徵。

| 資料 | χ<sub>FH</sub> | 亂數種子 | 每個條件筆數 |
|---|---|---|---:|
| 訓練 | 3.0、3.4、3.8、4.2、4.6 | 10 至 15 | 30 |
| 探索測試 | 3.2、3.6、4.0、4.4 | 71 至 74 | 16 |
| 固定模型設定後的保留測試 | 3.15、3.55、3.95、4.35 | 201 至 204 | 16 |

![探索集及保留集各四種時間間隔與雜訊條件，完整比較五個模型的平均絕對誤差](docs/errors.png)

**圖 7　五種估計的 MAE，越小越好。** 每欄斜線後的數字是輸入幀數。粗體是該列最低值。探索集曾用於選擇模型設定，以下以保留集解讀。

| 間隔步數 | 雜訊標準差 | 物理雙張 | 嶺迴歸單張 | 嶺迴歸雙張 | CNN 單張 | CNN 雙張 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | **1.32 × 10<sup>−13</sup>** | 0.0879 | 0.0796 | 0.1904 | 0.1553 |
| 1 | 0.0001 | 0.2102 | 0.0893 | **0.0790** | 0.1914 | 0.1815 |
| 10 | 0 | **0.0596** | 0.0848 | 0.0790 | 0.1485 | 0.1441 |
| 10 | 0.0001 | **0.0514** | 0.0861 | 0.0827 | 0.1366 | 0.1097 |

- **無雜訊單步**的物理誤差接近浮點精度，因為正向生成與反推採同一個離散式。這驗證了推導與實作的一致性。
- **有雜訊單步**時，兩幀差值很小，雜訊容易蓋過真實變化，雙張嶺迴歸的 MAE 較低。
- **間隔十步**時，累積的濃度變化較大，物理法在這批資料的兩列都較準。但跨步會帶入近似偏差，不能由兩個間距判定最佳取樣頻率。

[探索集逐筆預測](examples/predictions.csv) · [探索集 MAE](examples/mae.csv) · [保留集逐筆預測](examples/holdout/predictions.csv) · [保留集 MAE](examples/holdout/mae.csv)

![比較直接平均與先平方再平均在兩組資料、四種條件及單雙張輸入的 CNN 誤差](docs/pooling.png)

**圖 8　只改 CNN 的池化方式。** 每列依序標示步數、雜訊標準差、輸入幀數。橘方塊是直接平均，綠圓點是先平方再平均。以保留集的雙張、十步、有雜訊為例，MAE 從 **0.5256 降至 0.1097**。這支持保留局部起伏強度的做法，該列的物理式仍較準。各列重複使用種子，不能當成彼此獨立的大型樣本。[探索集池化對照](examples/pooling.csv) · [保留集池化對照](examples/holdout/pooling.csv)

### 4.6 和原論文的轉換時間相差多少？

與文獻 [1] 圖 5a 比較時，先在每個條件內平均種子 181、182 的預測時間，再與該條件的讀圖時間 T<sub>i</sub> 比較。下式的 K 是條件總數，e<sub>i</sub> 是有正負號的百分比誤差。

```math
e_i=100\frac{\bar t_i-T_i}{T_i},\qquad \mathrm{MAPE}=\frac{1}{K}\sum_{i=1}^K|e_i|
```

![26 個論文條件乘七種時間判準的百分比誤差，藍色為偏早，紅色為偏晚](docs/comparison.png)

**圖 9　全部 26 × 7 個時間比較。** 藍色負值表示提早，紅色正值表示延後。欄名下方是各方法的 MAPE。由左至右為 Euler 峰、界面邊數峰、H 增長峰、Q 峰、Γ 最大值、Γ<sub>C</sub> 增長峰與三峰中位數。最後一欄使用 H 增長峰、Q 峰和 Γ<sub>C</sub> 增長峰。另有對 H 加權的版本收在研究附錄。

| 對照範圍 | P 峰 | 能量加權界面增長峰 | 可觀察到的差異 |
|---|---:|---:|---|
| 兩種子、26 個條件 | 11.34% | 10.54% | Euler 峰為 56.02%，各條件的偏差差異很大 |
| 五種子、22 個直接求解條件 | 11.22% | 11.40% | 排名互換，方法優劣受樣本組成影響 |

最明顯的反例是 χ = 6.3，界面增長峰比讀圖值早約 55.5%。在固定步長對照中，步長減半後該峰仍為 22.960，讀圖值為 52.10。縮小時間步長未消除落差。單靠讀圖資料，無法判定作者的實際離散曲率算法。

[論文圖面讀值](research/reference) · [逐條件時間](research/results13/coarea_conditions.csv) · [Euler 對照](research/results13/conditions.csv) · [固定步長](research/results13/fixed.csv) · [拓樸、化學勢與失敗案例分析](docs/RESEARCH.md)

## 5 程式架構說明

`main.py` 是共用入口。示範會先把完整精度的濃度場交給量測與反推函式，再把顯示用影像轉成 8 位元。研究重算則從另一批封存量測開始，因此改動示範配方不會改寫論文對照表。

| 分工與檔案 | 主要函式 | 如何實作第 2 節的理論 | 可檢查的輸出 |
|---|---|---|---|
| [指令入口](main.py) | `arguments`、`main` | 解析模式、組成、網格及幀號，檢查前後幀順序 | 終端摘要、輸出位置 |
| [熱力學](research/phase.py) | `Physics.density`、`df`、`spinodal`、`linear_theory` | 2.1 至 2.3 的 f、f′、失穩邊界、最快模態的特徵時間與波長 | 圖 4 的穩定性預測 |
| [頻譜求解器](research/phase.py) | `CH._trial`、`_safe`、`advance`、`energy` | 以 `rfft2` 轉到頻域，除以含 q⁴ 的分母，再用 `irfft2` 還原。透過週期分部積分求梯度能 | 每一步的 φ、F、細分計數 |
| [實驗管理](experiment.py) | `simulate`、`shape`、`sweep`、`export` | 2.4 的門檻配合 `np.roll` 比較兩軸相鄰格點，按固定間隔保存快照，組合配方與種子 | 圖 1 至 5、`curve.csv`、`fields.npz` |
| [形貌量測](research/morphology.py) | `euler`、`rings`、`s2`、`first_minimum` | 計數週期頂點、邊和面，徑向平均自相關，插值得到 L | 圖 2 的 D、E、F |
| [物理反推](estimate.py) | `invert` | 2.6 中去掉零模，對複數頻譜做實係數最小平方法 | 圖 6 的 60 個估計值 |
| [資料模型](estimate.py) | `samples`、`features`、`ridge`、`patches`、`cnn`、`benchmark` | 2.7 的訓練與測試分離、特徵標準化、解正規方程、週期卷積與梯度更新 | 圖 7、8 和兩批逐筆預測 |
| [界面能](research/interface13.py)與[拓樸](research/topo11.py) | `weighted`、`candidates`、`pairs` | 2.5 的能量加權鄰差、有限持續區間及時間導數峰值 | 圖 9 的界面與拓樸判準 |
| [週期網路](research/network13.py)與[固定步長](research/implicit13.py) | `wrap`、`transitions`、`solve` | 檢查兩相繞行與門檻事件，另用非線性隱式求解檢查時間步長敏感度 | [網路摘要](research/results13/network_summary.csv)、[殘差](research/results13/integrator.csv) |
| [資料重算](research/replay.py) | `prepare`、`replay` | 在暫存目錄解開量測，依序分析，匯出逐條件誤差 | `out/rebuilt/` 或 `out/resimulated/` |
| [頁面資料](viewer.py)與[互動元件](viewer.html.in) | `historical`、`render`、`paint`、`chart`、`update` | 先算每一對相鄰幀的估計，將影像和曲線封裝成單檔，依滑桿同步顯示 | `PolyCH.html` |
| [圖表](figures.py) | `draw`、`evolution`、`stability`、`scan`、`inverse`、`scores`、`comparison` | 檢查快照與 CSV 時間、標準差，再重算對照場、反推曲線與第 4.6 節的百分比誤差 | 本頁九張 PNG |

### 怎麼核對程式正確性？

| [核心測試](tests/test_lab.py) | 檢查方法 |
|---|---|
| `test_thermodynamic_derivative`、`test_one_mode_growth_and_decay` | 用中央差分核對 f′，用單一波形檢查穩定與失穩時一步振幅變化 |
| `test_mass_energy_and_domain`、`test_invalid_parameters` | 確認測試軌跡的質量漂移、能量差、濃度範圍與不合法輸入處理 |
| `test_topology` | 檢查平移跨週期邊界、含孔圖形、全滿及空場 |
| `test_no_target_leakage`、`test_saved_predictions` | 檢查三組參數和種子的分離、已知 χ 的單步反推，從逐筆預測重算 MAE |
| `test_roundtrip`、`test_reference_scores` | 回讀濃度與時間，檢查頁面缺值處理及論文對照 MAPE |

本機 `python main.py check` 通過 **9/9**。另外執行 `node tests/verify_viewer.js`，以 [JavaScript 測試](tests/verify_viewer.js) 逐一切換預設頁面的 26 個條件、7 個判準、5 條曲線和 61 幀資料。此測試驗證資料更新，瀏覽器排版須另行檢視。

## 6 參考資料來源

1. [Lin、Chen 與 Yu（2023），Connecting Structural Characteristics and Material Properties in Phase-Separating Polymer Solutions: Phase-Field Modeling and Physics-Informed Neural Networks](https://doi.org/10.3390/polym15244711)，*Polymers* 15, 4711。第 2.1 節用於模型、數值法與參數，第 2.2 節用於了解 PINN 反問題，第 2.3 節及圖 2 至 5 用於形貌與轉換時間對照。依 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 對公開圖面數位化及色階解碼，衍生資料在 [research/reference](research/reference)，含讀圖近似誤差。
2. [Zhang 等，文獻 49](https://doi.org/10.1039/C9RA01118H) 與 [Cahn 與 Hilliard，文獻 50](https://doi.org/10.1063/1.1744102) 提供相區形貌與非均勻系統梯度自由能的物理背景。
3. [König、Ronsin 與 Harting，文獻 51](https://doi.org/10.1039/D1CP03229A) 與 [Inguva 等，文獻 52](https://doi.org/10.1039/D1SM00272D) 用於比較共存組成判準及化學勢的數值近似。
4. [QuantImPy 的 Minkowski 泛函文件，文獻 63](https://boeleman.github.io/quantimpy/source/quantimpy.minkowski.html) 和 [Newman 與 Ziff 的週期繞行方法](https://doi.org/10.1103/PhysRevLett.85.4104) 用於區分長度、拓樸與跨邊界連通性。示範中的四鄰計數由本專題實作。
5. [Modica 的界面能估計](https://math.jhu.edu/~js/Math742/modica.phase.pdf) 提供加權界面量與超額自由能之間的數學依據。取四方向加權量的增長峰作為時間判準，是本專題提出並測試的延伸。
6. [Kingma 與 Ba，Adam](https://arxiv.org/abs/1412.6980) 用於小型 CNN 的一階與二階動量更新。[NumPy FFT](https://numpy.org/doc/stable/reference/routines.fft.html)、[SciPy](https://docs.scipy.org/doc/scipy/)、[Numba](https://numba.readthedocs.io/)、[Matplotlib](https://matplotlib.org/stable/) 為運算與繪圖套件文件。實測版本見 [requirements.txt](requirements.txt)。

**程式來源與分工。** 本專題依文獻方程以 Python 實作，沿用並修改本專題早期版本。未取得論文作者的原始程式與訓練狀態。所引用的 QuantImPy 線上文件用於核對定義。各項功能的來源、改動和問題處理收在 [DEVELOPMENT.md](DEVELOPMENT.md)，工具協作及驗證方式收在 [AI_USAGE.md](AI_USAGE.md)。
