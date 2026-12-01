# PorousFlow interview presentation

Present slides 1–6 for the interview talk. Slide 7 is the optional one-page poster to leave on screen during questions. PowerPoint includes speaking cues in Presenter View. The rehearsal guide pairs each English passage with an explanation in Chinese. [PDF](PorousFlow.pdf) · [PowerPoint](PorousFlow.pptx) · [Speaker notes and interview questions](speaker_notes.md)

| Slide | Question it answers |
|---|---|
| 1 | Which pore geometries does a model need to see in training? |
| 2 | Why study a pressure map and permeability, and which prior work suggested those choices? |
| 3 | What does one example contain in each public dataset? How were examples split, and which models were fitted? |
| 4 | With the same starting weights and training budget, what happened on the same 57 Rough geometries after Rough examples were added? |
| 5 | On the same 225 Voronoi geometries, how did permeability error change when that geometry family was withheld from training? |
| 6 | How could an independent bench test establish whether a surrogate can help prioritize clean filter media? |
| 7 · Optional | Which part of the study would you like to revisit? Both experiments and the proposed bench test appear together on the original poster. |

The one-page poster is available separately for discussion or printing at 800 × 450 mm. [Print PDF](PorousFlow-overview.pdf) · [6,400 × 3,600 PNG](PorousFlow-overview.png)

## Where the study came from

- Li et al. (ICLR 2021) introduced the Fourier neural operator for learning mappings to entire solution fields. That idea informed the choice of model for the pressure experiment. [Fourier Neural Operator for Parametric Partial Differential Equations](https://arxiv.org/abs/2010.08895)
- Lukas Schröder’s FAU master’s thesis (2024) estimated permeability by first predicting a pressure field and extracting a pressure difference. PorousFlow evaluates the field and pressure-drop steps on the published Smooth and Rough data. [Thesis](https://www10.cs.fau.de/publications/theses/2024/Master_Schr%C3%B6derLukas.pdf) · [Pressure dataset, version 2](https://data.mendeley.com/datasets/29m6gyhy2r/2)
- Adam, Stallard, Fang and Li (2025) studied direct prediction of permeability from geometry using convolutional networks. PorousFlow uses their published finite-volume labels to compare training targets and test generalization to a withheld geometry family. [Paper](https://doi.org/10.1007/s11242-025-02239-4) · [Permeability dataset, version 2](https://data.mendeley.com/datasets/576dvrrsdx/2)

On slide 4 the uncertainty interval compares the same validation geometries, conditional on the three fitted seed pairs. On slide 5 the effect of withholding a geometry family varies widely. Voronoi MAPE went from 11.84% to 131.61%, while QSGS went from 55.63% to 55.77%. Removing Voronoi also reduced the training set from 3,147 to 2,097 images. [Pressure results](../final_a/README.md) · [Permeability results by family](../final_b/README.md) · [Label and split audit](../final_audit/README.md)
