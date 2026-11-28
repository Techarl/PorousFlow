# Decision log

- Preserve the official Smooth split, immutable Mendeley v2 files and encoded labels. Study Rough separately. Cross-family lineage remains unresolved.
- On 2026-11-28 the user approved direct scalar output C after two paired decoder trials. [Evidence and measurements](fno_decoder_protocol.md)
- Use all 798 Smooth train and 100 validation rows, model seeds 42 and 43, five epochs, batch 2, AdamW and constant LR 0.001 for a matched initial FNO and U-Net comparison. Report fixed-final metrics and keep the best weighted-validation checkpoint separately. Measure the larger published modes in a separate experiment.
