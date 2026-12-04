# AxisFold

AxisFold predicts RNA secondary structures, including pseudoknots, from a sequence using a matrix-free sparse axial model. This repository accompanies *AxisFold: Matrix-Free Sparse Axial Prediction of Long RNA Secondary Structures with Pseudoknots*.

| Directory | Contents |
| --- | --- |
| [axisfold](axisfold) | Training, evaluation, single-sequence prediction, configuration and the trained checkpoint |
| [datasets](datasets) | bpRNA-1m training, validation and test records with group assignments, and the masked Rfam test set |
| [predictions](predictions) | Per-RNA base-pair predictions on the bpRNA-1m and Rfam test sets, plus synthetic random RNA scaling runs |

## Datasets

| Benchmark | Files | Use |
| --- | --- | --- |
| bpRNA-1m, DivideFold split | [Training](datasets/dividefold/records/train.jsonl), [validation](datasets/dividefold/records/validation.jsonl), [test](datasets/dividefold/records/test.jsonl), [group assignments](datasets/dividefold/metadata/components.tsv) | 57,251 training RNAs, 2,544 validation RNAs and 10,174 test RNAs. AxisFold selects the checkpoint by validation Macro F1. Its default evaluation command scores the validation and test splits. |
| Rfam 15.1 | [Test records](datasets/rfam1403/records/test.jsonl) | 1,403 RNAs from 10 families. Each record contains the input sequence, projected reference pairs, scoring mask, family name and consensus provenance. |

JSONL base-pair indices start at zero. The bpRNA-1m records follow the upstream DivideFold split. The `source_file` and `source_row` fields identify the original CSV and row. [DivideFold data repository](https://github.com/Ashargin/DivideFold) · [DivideFold paper](https://doi.org/10.1371/journal.pone.0314837) · [bpRNA downloads](https://bprna.cgrb.oregonstate.edu/download.php)

The Rfam benchmark covers sequences of 501–1,459 nt from families undetected in the full bpRNA-1m collection using family identifiers and Infernal 1.1.5 searches at each model’s gathering threshold. MISL and ROOL contribute 378 sequences with a Published consensus. The other eight families contribute 1,025 sequences with a Predicted (RNAfold) consensus. For inference, pass the full `sequence` to the model. For scoring, use `id` to join each reference to its prediction and retain pairs only if both endpoints have `score_mask` equal to `"1"`. Apply this rule to both reference and predicted pairs. [Rfam 15.1 archive](https://ftp.ebi.ac.uk/pub/databases/Rfam/15.1/) · [Archived predictions](predictions/rfam1403)

## Predictions

Each method has one JSONL file for the [10,174 bpRNA-1m test RNAs](predictions/dividefold_test) and one for the [1,403 Rfam RNAs](predictions/rfam1403). The eight methods are AxisFold, DivideFold+, UFold-X, KnotFold, IPknot, LinearFold-C, RNA-par+RNAfold and RNAfold. UFold-X and the RNA-par component used retrained weights.

Join predictions to the corresponding test records by `id`. The `pairs` field uses zero-based indices on the full sequence. A successful prediction can contain an empty list of pairs. Rfam records also include a sequence hash and the resource measurements used in Figure 4 and Supplementary Table S5.

Figure 4c–d and Supplementary Table S5B use one shared random RNA at each tested length. The [initial runs](predictions/synthetic_random/initial) and [extended-timeout runs](predictions/synthetic_random/extended) contain 141 successful predictions and the IPknot timeout at 30,000 nt. Each successful record includes the input sequence and predicted pairs.

## Run AxisFold

Run the following commands from the repository root. The release was tested with Python 3.13.7. The CPU examples use the pinned packages below. For GPU training, install the CUDA-enabled build of PyTorch 2.9.0 for your system before installing the remaining requirements.

```bash
python -m pip install -r axisfold/code/requirements.txt
python axisfold/code/run.py verify
python axisfold/code/run.py evaluate --device cpu
python axisfold/code/run.py evaluate --predictions predictions/dividefold_test/AxisFold.jsonl
python axisfold/code/evaluate_rfam.py --predictions predictions/rfam1403/AxisFold.jsonl
```

The first evaluation runs the checkpoint on bpRNA-1m. The two commands with `--predictions` score archived results for bpRNA-1m and Rfam, respectively. Substitute any of the eight methods’ files for the corresponding benchmark. To rerun Rfam inference on full sequences and score both reference and predicted pairs under the consensus mask, use `python axisfold/code/evaluate_rfam.py --device cpu`. Training and single-sequence inference are described in the [model guide](axisfold/README.md).

## License

The AxisFold source code, configuration files, evaluation scripts, trained model weights (`axisfold/weights/best.pt`), and archived benchmark predictions (`predictions/`) are released under the [MIT License](LICENSE). No third-party baseline source code is redistributed in this repository.

The benchmark datasets in `datasets/` are derived from bpRNA-1m / DivideFold and Rfam 15.1 and remain subject to their respective upstream licenses and citation requirements.
