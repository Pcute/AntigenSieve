# AntigenSieve

**AntigenSieve: linking protein-level labels to testable residue-level evidence for proteome-scale vaccine antigen discovery**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
[![Web server](https://img.shields.io/badge/Web%20server-AntigenSieve-2ea44f)](https://ai4biosciences.com/AntigenSieve)

AntigenSieve ranks proteins across a pathogen proteome for experimental evaluation as vaccine antigens. For each protein, it also highlights residues that contribute to the prediction. The model learns from protein-level labels alone, without residue-level epitope annotations.

[Try AntigenSieve online](https://ai4biosciences.com/AntigenSieve/) to explore residue contributions along a protein sequence and on its three-dimensional structure, or to submit multiple proteins for batch prediction.

![Overview of the AntigenSieve architecture and experimental validation workflow](main_fig1_1205.jpg)

*AntigenSieve integrates molecular information at individual residues, assembles evidence for each protein and ranks candidates for experimental evaluation.*

## How AntigenSieve works

Protein-level labels tell us which antigens have evidence of protection. They leave two questions open. Which molecular features matter at each residue? How do residues that are far apart in sequence jointly inform a protein-level prediction?

### Context-adaptive residue integration

AntigenSieve aligns two complementary descriptions of each residue. Frozen SaProt encodes amino-acid identities together with Foldseek structural tokens. A parallel graph branch starts from frozen ESM-2 embeddings and uses two GATv2 layers to exchange information along residue contacts and backbone connections.

At each position, one pathway learns how much weight to give each representation. A second pathway selects a subset of experts to transform the two representations jointly. AntigenSieve adds and normalizes the two outputs so that the integration of sequence and structural information can vary from one residue to the next.

### Epitope-inspired evidence assembly

Residues separated in sequence can contribute to the same antibody recognition interface. Inspired by this organization, AntigenSieve separates the selection of informative residues from the retrieval of their context.

An initial multiple-instance learning (MIL) attention score ranks valid residues within each protein. The model selects the highest-ranked residues as representatives, four by default. Each representative attends to all valid residues to form a contextual summary. These summaries can overlap and draw on noncontiguous positions. The model combines them using weights derived from the representatives' initial saliency scores to predict the probability that the protein is a protective antigen.

## Findings from the manuscript

| Evaluation | Reported finding |
|---|---|
| Protective-antigen prediction | Mean PR-AUC was **0.7134** across five folds on PLGDL. PR-AUC was **0.90** on the independent iBPA benchmark. |
| Proteome-wide ranking | All **45** challenge-validated reference antigens ranked within the top **7.9%** of their respective *Brucella*, *Plasmodium* and mpox virus proteomes. |
| Prospective screening | Model rankings and experimental feasibility criteria narrowed **680** *Mycoplasma pneumoniae* proteins to **16** candidates. Three significantly reduced pulmonary bacterial burden in a mouse challenge model. |

### What do the residue rankings capture?

In **57 of 65 proteins**, replacing the highest-saliency residues with alanine in silico yielded a lower predicted protective-antigen probability than replacing an equal number of randomly selected lower-saliency residues. This comparison measures prediction sensitivity.

Because the antigen benchmarks lack comprehensive epitope annotations, the study also evaluated residue rankings against known catalytic sites. A separate instance of AntigenSieve was trained using only protein-level enzyme labels. Across **913 M-CSA proteins**, experimentally annotated catalytic residues were enriched among highly ranked positions, with a median per-protein average precision of **22.50%** and a median AP enrichment of **15.8-fold**. Catalytic-site annotations were reserved for evaluation.

## Input length

With the default 1,024-token limit, two tokens are reserved for special symbols and at most 1,022 residues are retained. For longer proteins, residue scores cover only the retained positions.

## Repository structure

```text
.
├── model.py           # AntigenSieve architecture, losses, metrics, and plots
├── train_single.py    # Stratified cross-validation training
├── test.py            # Evaluation, prediction, and interpretability export
├── process_data.py    # Sequence/structure preprocessing and feature caching
├── train_all.py       # Full-data training utility
├── ablation.py        # Ablation experiments
├── *_baseline.py      # Baseline models and evaluation utilities
└── util_*.py          # Analysis and visualization utilities
```

## Requirements

A CUDA-capable GPU is recommended for feature generation and training. The main software dependencies are:

- Python 3
- PyTorch
- PyTorch Geometric
- Transformers
- NumPy, pandas, SciPy, and scikit-learn
- Biopython
- Matplotlib and seaborn
- tqdm
- umap-learn
- openpyxl
- Foldseek
- Local ESM-2 (`esm2_t33_650M_UR50D`) and SaProt (`saport_650m_af2`) model directories

`test.py` uses `utils.foldseek_util.get_struc_seq` to generate Foldseek structural tokens. Ensure that this utility is available in the repository and that the Foldseek executable has permission to run.

## Data preparation

### Training data

`train_single.py` expects a preprocessed dataset with the following layout:

```text
processed_data/
├── manifest.json
└── samples/
    ├── 00000.npz
    ├── 00001.npz
    └── ...
```

Each manifest entry must contain `id`, `label`, and `file`. Each `.npz` sample must contain `struc_emb`, `graph_x`, `edge_index`, `graph_coords`, and `label`.

The filtering workbook supplied through `--filter_excel_path` must contain two sheets named `pos600` and `neg6000`. Protein identifiers are read from the first column of each sheet.

### Test data

For raw-data inference, the test workbook must contain these columns:

| Column | Description |
|---|---|
| `Protein ID (Uniprot/NCBI)` | Protein identifier used to locate its structure |
| `Sequence` | Amino-acid sequence |
| `Class` | Ground-truth class, such as `positive`/`negative` or `1`/`0` |

PDB files must be stored in one directory and named as follows:

```text
AF-<Protein ID (Uniprot/NCBI)>-F1-model_v4.pdb
```

On the first run, `test.py` generates and caches the processed features under the result directory. A later run can reuse that cache through `--processed_data_dir`.

## Usage

Run all commands from the repository root.

### Train with stratified cross-validation

```bash
python train_single.py \
  --filter_excel_path /path/to/plgdl.xlsx \
  --data_dir /path/to/processed_data \
  --save_dir ./checkpoints_single
```

By default, `train_single.py` uses five folds, focal loss and a maximum of 50 epochs. Training stops after 10 consecutive epochs without an improvement in validation PR-AUC. Each fold retains its best checkpoint. The script copies the checkpoint with the highest validation PR-AUC across folds to `checkpoints_single/<RUN_TIMESTAMP>/best_model.pth`.

**Cross-validation splits.** The manuscript describes folds constructed using sequence clustering to limit homology overlap. The default command above uses `StratifiedKFold` with class labels alone. It does not enforce separation of sequence clusters across folds.

### Test and export residue-level interpretations

```bash
python test.py \
  --excel_path /path/to/test.xlsx \
  --pdb_dir /path/to/pdb_files \
  --model_path ./checkpoints_single/<RUN_TIMESTAMP>/best_model.pth \
  --esm_path /path/to/esm2_t33_650M_UR50D \
  --saport_path /path/to/saport_650m_af2 \
  --foldseek_path /path/to/foldseek \
  --save_dir ./test_results
```

The architecture arguments used for testing must match the checkpoint. These include `--input_size`, `--hidden_size`, `--num_heads`, `--num_experts`, `--top_k` and `--num_clusters`. In this implementation, `--top_k` controls the number of experts selected per residue and `--num_clusters` controls the number of residue representatives selected per protein.

## Outputs

Training creates timestamped logs, per-fold checkpoints, metric summaries and learning curves. Testing writes the following files to `--save_dir`.

| File | Contents |
|---|---|
| `predictions.csv` | Protein identifiers, labels, predicted probabilities, classifications and summary statistics. |
| `interpretability_summary.json` | Top positive residue contributions, representative positions, attention peaks, interpolation weights and expert usage. |
| `residue_contributions.npy` | Signed contributions of individual residues to the positive-class logit. |
| `val_ids.npy` | Protein identifiers in the same order as the contribution arrays. |

The evaluation script also generates performance plots, interpolation and routing diagnostics, and UMAP and t-SNE projections when available.

**Interpreting the scores.** Initial MIL saliency determines which residues become representatives. The signed contributions in `residue_contributions.npy` describe how each residue affects the final positive-class logit. Positive values support the protective-antigen prediction and negative values oppose it. The scores suggest hypotheses for experimental testing. They do not establish epitope identity or protective efficacy.

**Choosing a threshold.** `Prediction_fixed` uses the specified threshold (default 0.5). `Prediction_optimal` uses a threshold chosen from the evaluation labels to maximize F1 and is intended for exploratory analysis.

## Citation

If AntigenSieve is useful in your research, please cite the accompanying manuscript:

```bibtex
@unpublished{zhao2026antigensieve,
  title  = {{AntigenSieve}: linking protein-level labels to testable residue-level evidence for proteome-scale vaccine antigen discovery},
  author = {Zhao, Yunxiang and
            Pan, Yunhui and
            Jiang, Shuyang and
            Liu, Ruyue and
            Lv, Peng and
            Kong, Decong and
            Shu, Linfeng and
            Huang, Minjie and
            Su, Yixin and
            Zhang, Guanying and
            Dong, Yunzhu and
            Chi, Xiangyang and
            Wei, Congwen and
            Li, Ruixuan and
            Zhang, Rui and
            Huang, Wenhua and
            Ren, Hongguang and
            Zai, Xiaodong and
            Chen, Wei},
  year   = {2026},
  note   = {Manuscript}
}
```

## License

AntigenSieve is released under the MIT License.
