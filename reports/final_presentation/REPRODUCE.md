# 复核与复现

从分支 `research/dual-task-expansion` 的仓库根目录运行。原研究基线为 `b91f54f4a2cbe15b4adc151c5362db3139a6f0bf`。以下命令使用 PowerShell。复算会重写相应的表或图，建议在独立工作树执行。快速核验只读取交付物。

## 1．核验交付版本

```powershell
conda activate porousflow
python scripts/final_freeze.py
```

该命令只需要 Python 3.11+、Git 和已检出的分支。它核对最终证据的 SHA-256、基础 Git 对象、两个 A 协议的全部种子和回放行数，以及 B 的九模型队列分母。逐文件摘要在 [交付清单](freeze.json)，输入、模型及其训练 / 选择 / 评价样本清单在 [基线审计](../final_audit/README.md)。

## 2．准备源数据和运行环境

本次 A 使用相邻主工作树 `../repo/data/raw` 中四个发布 HDF5 和相邻上游 `../upstream` 中的 FNO 实现。B 使用本研究工作树下已恢复的原生 JPEG、求解记录和逐行清单。基础环境为 Python 3.11、PyTorch 2.11.0、NumPy 1.26.4、scikit-learn 1.9.1，表格对照用 LightGBM 4.6.0。B 图像模型另需匹配的 torchvision 0.26.0。本机已有缓存可直接复用。

全新克隆可在当前仓库按下面的命令恢复输入，并在第 3、4 节把 `../repo/data/raw` 换为 `data/raw`。B 的完整审计需要十个发布方模型文件；逐行划分、解码修订和研究权重已随分支归档。若要独立重训 B 基线，请另开工作树，原始训练程序会写回实验目录。使用已冻结结果复核时，完成下面的数据准备后即可进入第 3 节。[基础环境与模型训练](../dual_task_reproduction.md) · [作者模型文件清单](../../data/metadata/dual_b_author_files.json)

```powershell
git clone https://github.com/NuxNux7/Permeability-from-FNO.git ../upstream
git -C ../upstream checkout --detach 96d63f67c333e46840f0c3b4f1bdfff2ab9b9085
python scripts/fetch_sandstone.py
python scripts/dual_b_data_restore.py
python scripts/dual_b_author_restore.py
python -m pip install --no-deps --target artifacts/dual_b_deps/packages lightgbm==4.6.0
```

## 3．从终态权重和逐图预测重建结果

```powershell
python scripts/final_a_report.py --data ../repo/data/raw --upstream ../upstream
python scripts/final_a_report.py --matched --data ../repo/data/raw --upstream ../upstream
python scripts/final_b_compare.py
python scripts/final_b_checkpoint_replay.py --torch-python "$env:USERPROFILE/.conda/envs/qa_agent_mineru/python.exe"
python scripts/final_audit_results.py --sandstone ../repo/data/raw
python scripts/final_figures.py --example-data ../repo/data/raw --upstream ../upstream
```

前两条先按调度回执校验权重，再在 CPU 上重新预测每个场。三个种子各有原 Smooth、合训、同初值 Smooth 三个终态，共 9 × 157 次场预测。两个协议共用合训终态。逐图检查 RMSE、相对 L2、压降绝对误差和编码空间 RMSE，容差为 `rtol=1e-3, atol=1e-7`。报告同时给出跨种子波动和按几何组配对重采样区间。计时随硬件和系统负载变化，冻结摘要针对实际交付版本。

B 的整表比较重建 18,450 条常规评估记录和 4,860 条整家族或目录留出记录。独立回放用原始 JPEG 和终态模型重新预测内部测试集，9 × 675 = 6,075 条均通过冻结容差。表格预测逐行一致，三个图像模型的最大绝对差为 2.90×10⁻⁷。若当前 Python 同时包含两套模型的依赖，可以省略 `--torch-python`。基线审计另按原训练组重拟合表格估计器。三种图像模型的外部评估可在匹配的 torch / torchvision 环境下用以下命令从权重回放。[内部权重回放](../final_b/internal_checkpoint_replay.csv) · [图像模型归档](../dual_b_neural/README.md)

```powershell
conda activate qa_agent_mineru
python scripts/dual_b_neural_report.py small_cnn
python scripts/dual_b_neural_report.py resnet18
python scripts/dual_b_neural_report.py vgg19_control
```

## 4．从初始权重重训 Task A

下列 CPU 入口可在无共享调度器的机器使用。每次调用在新的 Python 进程中运行冻结的训练函数，核对原始 HDF5、划分、固定上游架构与实际初始参数字节。每个输出目录须为新路径，含终态权重、优化步数和全部验证行。完整比较使用默认 1,640 步。硬件与浮点内核差异会影响从零训练的优化轨迹。

```powershell
conda activate porousflow
foreach ($seed in 42,43,44) {
    foreach ($model in 'smooth_fill','combined_fill','smooth_matched') {
        python scripts/final_a_cpu_refit.py --seed $seed --model $model --out "artifacts/refit/$seed/$model" --data ../repo/data/raw --upstream ../upstream
        if ($LASTEXITCODE) { throw "Refit failed for $seed $model" }
    }
}
```

本次正式 GPU 结果由主机共享调度器计量。原顺序额外训练四次，用时 590.14 秒；同初值补充训练三次，用时 362.52 秒。本轮合计占用共享 GPU 952.66 秒，约 15 分 53 秒。冻结请求保存了实际命令、输入 SHA-256、源版本和输出列表；完成回执保存终态摘要与运行时间。种子 42 的两个原流程终态沿用基线。[原种子 42](../dual_a_deep/combined/gpu_receipt.json) · [43/44 请求](../final_a/gpu_request.json) · [43/44 回执](../final_a/gpu_receipt.json) · [同初值请求](../final_a/init_matched_gpu_request.json) · [同初值回执](../final_a/init_matched_gpu_receipt.json)
