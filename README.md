# Detecting Dataset Bias in Sound Event Classification: Classical versus Pretrained Models

Code for the article of the same title (V. Gherman, A. Gherman, E. Bîtca; Technical University of Moldova, 2026).
It trains four infant-cry detectors on Donate-a-cry + ESC-50, tests whether they learn the
recording collection instead of the cry, and evaluates them on an external dataset (ICSD).

All code is in `src/`. It uses standard libraries for the building blocks (librosa for audio
features, scikit-learn for the classical models and metrics, TensorFlow/Keras for the CNN, and
Google's pretrained YAMNet from TensorFlow Hub).

## What each script produces

| Script | Purpose | Article |
|---|---|---|
| `src/common.py` | Clip list, labels, recording groups, 5 folds, 1 s windows (hop 0.5 s), peak normalisation; `BANDLIMIT=1` switches to the equal-bandwidth (8 kHz) variant | Section 2 |
| `src/features.py` | MFCC statistics, log-Mel spectrograms, YAMNet embeddings and class scores | Section 2 |
| `src/train.py` | Grouped 5-fold cross-validation with inner grid search; MFCC + SVM, MFCC + random forest, log-Mel + small CNN, YAMNet + logistic regression | Section 2 |
| `src/evaluate.py` | PR-AUC (pooled and ESC-50 subset), per-source recall, alarm rule, false alarms per hour, PR curves | Tables 1–2 |
| `src/extra.py` | Source probe, PCA figure, bootstrap confidence intervals, noise robustness | Section 3.2, PCA figure |
| `src/prevalence.py` | Prevalence-controlled comparison (Donate-a-cry cries at 2 %) | Table 1, Supplementary S1.5 |
| `src/icsd.py` | External test on the ICSD test split (window and episode level) | Table 3 |
| `run_all.py` | Runs everything in order (both the original and the equal-bandwidth run) | — |
| `compare.py` | Compares a new run with the published outputs in `results_original/` | — |

## Data (not included; download it yourself)

The datasets belong to third parties and are not redistributed here. Place them as follows:

```
data/
  ESC-50-master/                     https://github.com/karolpiczak/ESC-50   (CC BY-NC 3.0)
  donateacry-corpus-master/          https://github.com/gveres/donateacry-corpus   (ODbL 1.0)
    donateacry_corpus_cleaned_and_updated_data/
  icsd/raw/                          https://huggingface.co/datasets/QingyuLiu1/ICSD   (gated, CC BY-NC-SA 4.0)
    metadata/test/real_strong_test.tsv, synth_strong_test.tsv
    audio/test/real_strong_test/, synth_strong_test/
```

ICSD requires accepting its terms on Hugging Face; only its test split is used, and only for testing.
YAMNet (`https://tfhub.dev/google/yamnet/1`) is downloaded automatically into `data/tfhub/` on first use.

## Running

Python 3.11, CPU only.

```
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python run_all.py
```

`run_all.py` writes intermediate files to `cache/` and `cache_bl/` (about 6 GB) and all tables,
figures and JSON outputs to `results/` (`main/`, `bandlimited/`, `icsd/`), then writes
`results/comparison.md`. Finished steps are skipped when it is restarted.
Single scripts can also be run from `src/`, e.g. `python evaluate.py ../results/main ../results/main/eval.json`.

Seeds are fixed (42 for training and the inner search, 0 for PCA, bootstrap and prevalence draws).
Small differences in the last decimal may still occur on other hardware, mainly for the CNN
(TensorFlow on CPU is not bit-for-bit deterministic across machines).

## Published outputs

`results_original/` holds the outputs from which the article's numbers were taken, including the
hyperparameters selected in each fold (`train_*.json`).

## Reproducibility check (re-run from the raw audio on a different PC, December 2026)

`results/comparison.md` compares every number of a complete re-run with `results_original/`:

* **MFCC + SVM, MFCC + random forest, source probe, PCA, bootstrap, equal-bandwidth SVM/RF:** identical.
* **YAMNet + logistic regression and the direct YAMNet score:** all headline numbers identical
  (e.g. PR-AUC 0.977 / 0.756, ICSD 0.787 / 0.803, 19.6 % missed ICSD episodes); a few alarm counts
  differ by one or two events, from floating-point differences in YAMNet on a different CPU.
* **Log-Mel + small CNN: not reproduced exactly.** TensorFlow training on CPU is not deterministic
  across machines, early stopping ended at different epochs, and the results moved: PR-AUC on the
  ESC-50 subset 0.389 instead of 0.308, ICSD real 0.522 instead of 0.479, missed ICSD episodes
  55.4 % instead of 73.2 %. The CNN results of the article are therefore one run of a model whose
  results vary between runs; the conclusions drawn from the other models are unaffected.

## Licence

Code: MIT (see `LICENSE`). The datasets keep their own licences.
