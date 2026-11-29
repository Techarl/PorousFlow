# 双任务复现

本次独立工作树从 main 的 `b88569639bcc311f31ca534a5575792de11c5ec4` 建立，分支为 `research/dual-task-expansion`。仓库根目录是下列命令的工作目录。当前机器已安装 porousflow 环境，使用 Python 3.11、NumPy 1.26.4、scikit-learn 1.9.1 和 PyTorch 2.11.0+cu128。下文的两个源路径是本机此次运行使用的位置。换机器时可指定同一数据与同一上游提交的新位置。

## A．压力场

已有四个 HDF5 的机器直接指向该目录。全新机器可在克隆的研究分支中执行 `python scripts/fetch_sandstone.py`，随后将下方 `$source` 改为当前仓库。上游开源模型代码使用固定提交。训练与验证文件的大小、SHA-256、逐文件标度保存在审计中。[发布数据](https://data.mendeley.com/datasets/29m6gyhy2r/2) · [HDF5 核验与基线](dual_a_cpu/README.md)

```powershell
conda activate porousflow
$source = '../repo'
$upstream = '../upstream'
git -C $upstream rev-parse HEAD
# 96d63f67c333e46840f0c3b4f1bdfff2ab9b9085
python scripts/dual_a_cpu.py --data "$source/data/raw"
python scripts/dual_a_deep_eval.py --source $source --upstream $upstream
python scripts/dual_a_deep_report.py --data "$source/data/raw" --upstream $upstream
```

CPU 脚本会重新核验 HDF5、建立几何组、拟合 POD 和 Ridge，生成逐图预测误差与模型。神经网络的历史回放与本次合训权重均随分支保存。可先用已归档权重在 CPU 上校验。重新训练的程序、输入哈希、资源上限、网络参数和命令位于共享调度请求中。共享机器通过主调度器提交该命令。[上游模型仓库](https://github.com/NuxNux7/Permeability-from-FNO/tree/96d63f67c333e46840f0c3b4f1bdfff2ab9b9085) · [合训结果与回放说明](dual_a_deep/README.md) · [A 的调度请求](dual_a_deep/gpu_request.json)

## B．发布 K 标签

恢复使用 Mendeley v2 完整文件清单和 SHA-256。下列命令复用主工作树已校验的 JPEG、数值记录及元数据；全新克隆可去掉 `--source-root ../repo`。C 编译器用于验证发布方的 stb_image 解码器。恢复后的原始文件、压缩分块和编译产物均在本工作树的 artifacts 目录。[发布数据](https://data.mendeley.com/datasets/576dvrrsdx/2) · [逐批审计与资源用量](dual_b_data.md)

```powershell
python scripts/dual_b_data_restore.py --source-root ../repo
python scripts/dual_b_data_audit.py
python scripts/dual_b_data_report.py
python scripts/dual_b_data_decoder.py
python scripts/dual_b_data_report.py --stb
python scripts/dual_b_pixels.py --generate
python -m pip install --no-deps --target artifacts/dual_b_deps/packages lightgbm==4.6.0
python scripts/dual_b_models.py
python scripts/dual_b_models.py --target log
python scripts/dual_b_errors.py
python scripts/dual_task_figure.py --data "$source/data/raw"
```

原始 PIL 审计清单 `dual_b_rows.tsv` 和原始分组文件是 GPU 调度冻结时的输入，已随分支保存。最终评价使用 `dual_b_rows_stb.tsv`，两种解码下全部合成训练输入相同。主结果在 `reports/dual_b_models/final_stb`。其下的 `fits` 可直接在版本匹配的 scikit-learn / LightGBM 环境加载。Ridge 的标准化器已包含在保存的 pipeline 中；读取对数目录的估计值时使用自然指数还原。[孔隙率、Ridge 与 LightGBM](dual_b_models/README.md)

影像神经网络的归档报告使用 PyTorch 2.11.0 和 torchvision 0.26.0。此次使用本机已有的 qa_agent_mineru 环境。CPU 回放命令读取归档预测、权重和调度回执，重新评估经过解码复核的外测切片。本地重新训练了小型 CNN、ResNet18 和 VGG19 卷积结构对照。作者发布的 VGG19 与 ResNet34 另有权重恢复与校准记录。[神经网络调度请求](dual_b_models/queue) · [作者权重恢复与校准](dual_b_author/README.md)

```powershell
conda activate qa_agent_mineru
python scripts/dual_b_neural_report.py small_cnn
python scripts/dual_b_neural_report.py resnet18
python scripts/dual_b_neural_report.py vgg19_control
```

研究训练程序会写入自己的结果目录。重跑整套实验可使用新的 worktree；仅需复核的场合可读取归档指标与预测。训练时间与推理延迟取决于硬件、计时范围和缓存状态。所有会消耗 GPU 的训练均由同一主调度账本计费。

在 porousflow 环境下执行 `python scripts/dual_task_verify.py` 可从保存的表格模型复算发布的预测，核验两个任务的划分、最终数值等级和四个 GPU 作业的回执。
