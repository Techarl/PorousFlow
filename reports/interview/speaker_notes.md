# PorousFlow · Six-slide interview talk

Read the English passages aloud for a four- to five-minute talk. The Chinese cues explain what to point at and how to move to the next slide. Keep the exact values on screen and round them when speaking.

## 1 · The question

> Imagine pushing air through two clean pieces of filter material at the same flow rate. One may take more pressure than the other. Could a pore image help us anticipate that difference? I used two public simulation datasets to ask when a model’s predictions hold up as the geometry changes.

**中文提示**　把听众带到两块样品前：同样大小、同样流量，哪块吹起来更费劲？这是研究的出发点。翻页时接一句 “That led me to two ways to describe what happens inside the material.”

## 2 · Why a pressure field and a permeability?

> I came to this from computer science. Preparing for a filtration role at Donaldson made me curious about what a model could learn from earlier flow simulations. Li and colleagues showed how a Fourier neural operator could learn a whole solution field. Schröder used that idea to predict a pressure map in porous material. Adam and colleagues took a different route and predicted permeability directly from an image. A pressure map shows where pressure falls. Permeability tells us how readily fluid passes through the material. I used those two approaches to test what happens when the training geometries change.

**中文提示**　先指局部，再指整体。压力场是每个流体位置的压力，取上下游的压力差就得到压降。渗透率是材料整体的一个数。在适用达西定律的流动条件下，同一流体、厚度和面速度下，渗透率越高，需要的压降越小。这给两个研究目标一个共同的物理理由。翻页时问 “What did one training example look like in each case?”

| Prior work | What it contributed |
|---|---|
| Li et al., ICLR 2021 | An architecture that learns mappings to solution fields. [Fourier Neural Operator for Parametric Partial Differential Equations](https://arxiv.org/abs/2010.08895) |
| Lukas Schröder, FAU master's thesis, 2024 | A porous-media example that predicts a full field and uses pressure drop to derive permeability. PorousFlow evaluated the field and its pressure drop. [Estimating the Permeability of Porous Media with Fourier Neural Operators](https://www10.cs.fau.de/publications/theses/2024/Master_Schr%C3%B6derLukas.pdf) |
| Adam, Stallard, Fang & Li, 2025 | Direct image-to-permeability prediction. The authors already investigated log targets and the effect of geometry diversity. [A General Framework for Predicting Permeability in Porous Structures Using Convolutional Neural Networks with Error Estimation](https://link.springer.com/article/10.1007/s11242-025-02239-4) |

## 3 · What counted as one example?

> For the pressure task, one example was a sandstone geometry paired with a simulated pressure at each grid location. I decoded the published lattice Boltzmann output and trained on about thirteen hundred pairs. I evaluated on the publisher’s separate Smooth and Rough files. For permeability, one example was a geometry paired with one number from a finite-volume flow solver. I trained on just over three thousand images and kept separate development and test groups. The models learned separately. That let me compare both field predictors and simpler models that use a few measurements of the pore geometry.

**中文提示**　指左边的一张图和一整张答案，再指右边的一张图和一个答案。两套数据都由论文作者运行数值模拟得到标签。右边的模型直接读几何信息，训练时不接收左边预测的压力。下一页说 “I first changed which geometries the pressure model got to see.”

| | Training and evaluation | Models to mention if asked |
|---|---|---|
| A · Schröder’s 2025 release, with 2D geometries credited to Geng, Zhai & Li | 798 Smooth + 513 Rough = 1,311 training pairs, in 1,307 identifiable groups. U-Net tuning used 1,146 fit / 165 development. Its final refit used 1,311. The main paired FNO comparison used a fixed update budget. Official evaluation used 100 Smooth + 57 Rough. | Fourier neural operator (FNO), multi-scale U-Net, POD + Ridge and an FNO geometry-input variant. [Source data](https://data.mendeley.com/datasets/29m6gyhy2r/2) · [Group and split audit](../final_audit/README.md) |
| B · Adam and colleagues’ 2025 release | 4,500 synthetic candidates grouped by release ordinal across folders. Excluding 3 inconsistent training records left 3,147 train / 675 development / 675 internal test. Another 400 foam slices and 300 carbon slices came from two specimens in total. | Ridge regression and LightGBM on geometry features, plus a small CNN, ResNet18 and VGG19 on images. [Source data](https://data.mendeley.com/datasets/576dvrrsdx/2) · [Models and cohorts](../final_b/README.md) |

## 4 · What changed when Rough examples entered training?

> I trained the same pressure model twice for each of three seeds. One run saw Smooth examples only. The other also saw 513 Rough examples. Within each pair I matched the starting weights and the number of training updates. On the same 57 Rough validation images, the average field error fell by about three quarters. I also took the pressure difference between the ends of each predicted field. The error in that difference fell by about 62 percent. On Smooth images the change was small and varied across seeds.

**中文提示**　74% 是相对于原模型的场误差降幅。62% 讲的是压降**预测误差**的降幅，样品本身的压降没变。加入 Rough 后训练图也变多了，这批补充数据的收益可以测量，几何多样性与数量各自贡献多少仍待区分。转到 B 时说 “Then I tried the reverse question. What happens if I leave a whole geometry family out?”

需要精确值时，Rough 的平均场 RMSE 为 0.003681 → 0.000941，降幅 74.45%。三个配对种子各训练 1,640 步，按几何组重采样、固定三对已拟合模型的 95% 区间为 65.49%–80.85%。Rough 压降 MAE 降低 62.30%。Smooth 场 RMSE 平均降低 0.58%，区间跨零。评价使用官方验证文件，历史开发中接触过这些文件，原始试样谱系也未完全解析。[Paired results](../final_a/README.md)

## 5 · What failed on unfamiliar geometries?

> Here each image gets one permeability prediction. On the internal test set, training on log permeability reduced the mean absolute percentage error from about 73 to 39 percent. The test on the right asks something different. I scored two log-target models on the same 225 Voronoi images. One had trained on other Voronoi examples. Its average error was about 12 percent. The other had seen none, and the error rose to about 132 percent. Removing that family also shrank the training set, from 3,147 to 2,097 images.

**中文提示**　Voronoi 在这里指生成孔隙图案的一种方法。它像你说的“训练时没见过 C 类”，但模型实际交出的答案是每张图的渗透率。先帮听众认清左右两个对照，再指出同一批 225 张图把测试难度固定住了。结尾说 “Before using a prediction to prioritize a real material, I’d want one more piece of evidence.”

MAPE 是每张图的绝对误差除以该图的发布方参考值，再取平均；单张误差可以超过 100%。log-K 模型改善了内部相对误差，原值模型的绝对误差略小。这里衡量的是与发布方数值结果的一致程度。项目中达到 Tier 1 独立物理验证标准的 K 标签为零，且全部 300 张碳电极切片均未通过发布方的连续性残差门槛。[Internal and family-held-out results](../research_summary.md) · [Label audit](../final_audit/README.md)

## 6 · How would we test a real filter medium?

> This last slide is a proposed experiment. I’d start with clean material samples and agree on a useful pressure tolerance with the test engineer. I’d calibrate on some specimens, then reserve whole new specimens for testing. On the bench we would pass air through each sample at a set face velocity and measure the upstream and downstream pressures. Could the model tell us which candidate to test first, within that tolerance? If a structure were unfamiliar, or the predicted gap too small, I’d send it to calibrated simulation or the bench.

**中文提示**　*Pilot* 在这里就是“小规模试验”；*clean* 指滤材还没有积尘。*Coupon* 是裁下并固定在夹具中的小块试样。*Face velocity* 是体积流量除以迎风面积。上下游各有一个测压口，两处读数相减就是实测压降 ΔP。新试样的所有切片都要一起留出。用实测值校准后，在预先保留的其他试样上检验排序；之后再用新测量更新模型。此次研究用的是公开二维模拟，A 给出格子压力，B 给出数值渗透率。与真实滤材的帕斯卡压降对上、采集独立台架测量，都是试点要做的工作。收尾可问 “What difference in clean pressure drop would change which sample you test next?”

## Five likely questions

第 6 页讲完即可进入问答。需要一起看图时，翻到第 7 页，把海报留在屏幕上。左侧对应压力场与压降，右侧对应渗透率和 Voronoi，右下角是刚刚讨论的滤材台架试验。

1. **Isn’t this just a model struggling with a new class?** “That intuition is right about the input shift. What surprised me was how much it depended on the family. Withholding QSGS barely changed percentage error, from 55.63 to 55.77 percent. Withholding Voronoi took it from about 12 to 132 percent. I could measure that difference by keeping the same 225 test geometries for each family and predicting a numerical property for each one.” [Families represented in training](../final_b/synthetic_family.csv) · [Same families withheld](../final_b/out_of_family_or_folder.csv)
2. **What makes the pressure comparison fair?** “Both runs in each pair have the same architecture, starting weights, update budget and validation images. Adding Rough improves the absolute error. On Rough, the mean per-image relative L2 error was still 1.093, compared with 1.000 for a zero field. I’d also want a size-matched training comparison.” [Matched-seed results and relative errors](../final_a/README.md)
3. **Why take the logarithm of K?** “K spans orders of magnitude. A tenfold change at the low end then has the same log difference as a tenfold change at the high end. With the same five geometry features, the log-target model lowered internal percentage error, while the raw-target fit had slightly lower absolute error.” [Raw- and log-target metrics](../research_summary.md)
4. **Did the family holdout prove why the model failed?** “It measured the effect of removing those training examples. Coverage and sample count changed together. To separate them, I’d compare training sets of the same size, varying whether Voronoi examples are included.” [Family-held-out scores](../final_b/out_of_family_or_folder.csv)
5. **What would make the bench comparison convincing?** “I’d reserve whole specimens, match the fluid, thickness and face velocity, and measure the actual pressure difference. I’d test whether the error could reverse the choice between candidates. Seven hundred slices from two specimens give very little evidence about a third specimen.” [External cohorts and label checks](../final_b/README.md)

**Pronunciation.** *Permeability*（渗透率）读作 **per-mee-uh-BIL-uh-tee**，重读 **BIL**。练习时可以先说 “How easily does fluid pass through this material?”，再说 “That property is called permeability.” *Porosity*（孔隙率）说的是孔隙占多少，*permeability* 说的是流体通过有多容易。两幅图即使孔隙占比相同，连通情况也可能不同。[Cambridge pronunciation and audio](https://dictionary.cambridge.org/us/pronunciation/english/permeability)
