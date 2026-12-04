# AxisFold model

The [source](code) contains the sequence encoder, retrieval, block routing, axial scorer, decoding, loss, training and evaluation. The [configuration](config/inference.json) specifies the model and data splits. The [trained checkpoint](weights/best.pt) has 855,937 parameters and uses a fixed score cutoff of zero. It was selected by validation Macro F1 at epoch 30 with seed 17.

Run these commands from the repository root. On a fresh checkout, bpRNA-1m evaluation and single-sequence prediction use the bundled checkpoint. If you have trained a model in the default directory `runs/axisfold_seed17/`, those commands use its best checkpoint. An explicit `--run-dir` selects a training run. The Rfam inference command always uses the bundled checkpoint.

```bash
python axisfold/code/run.py verify
python axisfold/code/run.py evaluate --device cpu
python axisfold/code/run.py evaluate --predictions predictions/dividefold_test/AxisFold.jsonl
python axisfold/code/run.py train --device cuda --run-dir runs/training
python axisfold/code/run.py resume --device cuda --run-dir runs/training
python axisfold/code/evaluate_rfam.py --device cpu
python axisfold/code/evaluate_rfam.py --predictions predictions/rfam1403/AxisFold.jsonl
```

The verification command checks SHA-256 hashes for both benchmarks, the grouping table and the bundled checkpoint. bpRNA-1m evaluation writes validation and test predictions and metrics under `runs/`. Rfam evaluation prints per-RNA Macro F1 (as a fraction) for all 1,403 RNAs and the Published and Predicted subsets. To score another method, pass its Rfam JSONL file to `--predictions`.

The archived AxisFold predictions were generated on CUDA for bpRNA-1m and on CPU for Rfam. CPU inference on bpRNA-1m can change individual base pairs. To repeat the original bpRNA-1m inference setup, use `python axisfold/code/run.py evaluate --device cuda`. To reproduce the published scores directly from the original pair sets, use the commands with `--predictions`.

For any of the eight archived bpRNA-1m prediction files, `run.py evaluate --predictions FILE` prints the overall scores and the length- and span-stratified results in Supplementary Tables S3–S4. Multiply fractions by 100 for percentages. Overall Macro F1 and Precision use all 10,174 RNAs. Overall Macro Recall uses the 10,076 with reference pairs. Within a span bin, Macro F1 uses only RNAs with reference pairs in that bin, while Micro scores pool all RNAs.

To exercise both training phases on a small subset, run `python axisfold/code/run.py smoke --device cpu` from a fresh checkout. For single-sequence inference, pass the full RNA sequence to `python axisfold/code/run.py predict --device cpu --sequence SEQUENCE`.
