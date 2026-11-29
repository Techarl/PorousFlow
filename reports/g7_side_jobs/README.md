# Independent residual-pressure modeling requests

Three separately metered runs kept the 111/22 native training/development groups and their x2 targets. A fixed positive geometry regression predicts tap drop. The FNO learns a unit-drop pressure shape, projected to retain the prescribed taps. The preregistered comparator combines the same geometry regression with a rank-eight POD shape. All model choices and checkpoint selection used training and development only.

| Seed | Selected update | Mean relative core error | Relative core error / POD | Ordinary drop error / POD | GPU worker s |
|---|---:|---:|---:|---:|---:|
| [42](g7plus-residual-s42.json) | 960 | 60.18% | 0.8710 | 1.0000 | 161.72 |
| [43](g7plus-residual-s43.json) | 320 | 62.00% | 0.8973 | 1.0000 | 154.14 |
| [44](g7plus-residual-s44.json) | 960 | 61.33% | 0.8876 | 1.0000 | 153.51 |

Across the three fits on the same 22 groups, the mean core error was 61.17% against 69.10% for POD. The ratio was 0.8853 with a paired group-bootstrap 95% interval of [0.7777, 0.9945]. On the 21 groups with paired x4 references it was 0.8894 [0.7807, 1.0043]. Both models have the same tap-drop error by construction. These development comparisons qualify the three fits for further study under the side protocol. They carry no fresh held-out evaluation.

The three jobs consumed 469.37 GPU job-seconds in the main G7 meter and wrote 9,847,352 bytes of registered outputs, with zero downloads. An initial review for seed 44 expired when an unrelated worktree file changed. Dispatch rechecked the source and all 283 bound input files before its single GPU run. Each linked receipt includes the source revision, input manifest, output hashes and central meter identity. [Shared budget and resource ledger](../g7_resources.json)

The paired summary was read from the independent worktree at `reports/g7_plus/residual-s42-43-44/seed_summary.csv`, SHA-256 `bed6f7692509b6462b60d9f630332fe3d04a46a708bd1b7f2ea66a6ada116df6`. The normalized metrics above can also be obtained from the three signed prediction exports and the original geometry baseline.

## Dual-task modeling window

Four independent requests ran serially on the primary GPU meter. The scheduler reserved 8,636 seconds for the four outstanding H512 assignments at every dispatch. The four workers used 1,146.83 seconds in total, produced 25 registered files (132,893,547 bytes), and downloaded zero bytes. Each receipt records the measured duration, output hashes, source identity and evaluation cohort.

| Request | Evaluation | GPU job seconds |
|---|---|---:|
| [Pressure-field comparison](dual-a-native-s42.json) | Four seed-42 models, 100 Smooth and 57 Rough published validation rows | 620.48 |
| [Small CNN](dual-b-small-cnn-s42.json) | Released numeric K, published-scalar sensitivity | 25.43 |
| [ResNet18](dual-b-resnet18-s42.json) | Same split and training protocol | 92.35 |
| [VGG19 control](dual-b-vgg19-control-s42.json) | Same split and training protocol | 408.57 |

The permeability workers selected their epoch on 675 synthetic development rows. They scored 675 internal test rows and exported the external strata separately. The audit found zero synthetic Tier 1 labels. These scores measure agreement with the released K values.
