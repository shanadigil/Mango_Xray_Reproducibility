# Reproducing the simulated mango radiography experiment

This supplement accompanies *Hybrid classification of internal defects in mango X-ray images using simulated pulp and kernel patterns*. It contains the numerical data, both complete run logs, model checkpoints, program files and verification scripts. All images were generated computationally. The two binary targets represent imposed attenuation changes in the pulp and kernel regions of a mathematical object. They cannot establish a biological diagnosis, performance on commercial fruit or a safe scanner setting.

## Quick verification

Extract the ZIP into a writable directory. In PyCharm or a terminal, select an isolated Python 3.12 environment and work from the folder containing this README. The calculations use the CPU. No external data or cloud account is required.

```sh
python -m pip install -r requirements.txt
python verify_runs.py
python code/audit.py
python verify_intervals.py
```

- **verify_runs.py** checks the recorded file hashes across two runs, the 11 original benchmark tables, every epoch metric and checkpoint, and the paired training-seed estimates in Table 10. Elapsed times are excluded from exact equality checks.
- **code/audit.py** recomputes decision counts, confusion matrix, mAP, AUROC, macro-F1, Brier score and exact agreement from saved per-object scores.
- **verify_intervals.py** rebuilds 2,000 whole-batch resamples with explicit repeated observations. It calls the scikit-learn average precision function and checks the 18 confidence intervals for the four-layer CNN, local hybrid and their paired contrast. This is a second implementation of the calculation, using the same random draws. Add `--export` to refresh checks/bootstrap_draws.csv.

Verification can be performed without training or overwriting the archived data. Keep the archive intact for a baseline comparison.

## Rebuild from an empty directory

```sh
python reproduce.py new_run
python verify_intervals.py --data new_run/data
```

The first command creates a fresh folder and refuses to overwrite one that already exists. It copies the experiment scripts, generates the data and trains both encoders. It evaluates the primary models, verifies the stored probabilities, fits the supplementary seeds, computes uncertainty and regenerates numerical plots. All eight commands and their exit codes appear in the new logs/stages.jsonl file. The driver writes its comparison with the included data to new_run/logs/comparison.json if all stages complete. Use a different directory name for any further run.

The original execution used Python 3.12.16 on Debian 13 (Linux x86-64). The process could see nine logical processors on an AMD EPYC 9V74 and 10,206,448 KiB of RAM (9.73 GiB). No GPU was used. The code allows four generation workers and six training workers with a single numerical library thread per process. The package versions and BLAS details are in logs/environment.json and repeat_logs/environment.json. The resources visible to the process are not necessarily the physical host capacity.

The two reported runs were made on the same runtime. Differences in floating-point kernels, hardware, dependency versions, CSV line endings and compression libraries can affect exact equality or the selected checkpoint. An audit failure on another system warrants checking the stage logs and comparing the numerical outputs with the archived results. Table 7 is a strict equality test on the reported decision counts. No run in this archive changes the original test split.

## Experimental design

- The 2,880 distinct objects are grouped into 60 simulated batches of 48. Batches 0–31 were used for training, 32–39 for validation and 40–59 for testing. A second projection of each of the 960 test objects used one quarter of the nominal incident count. The total of 3,840 projections therefore does not represent 3,840 independent objects.
- The primary experiment uses seeds 13, 37 and 73. For each model and target it averages validation probabilities before selecting an F1 threshold. It then applies that threshold to averaged test probabilities. The handcrafted model is deterministic and is stored under seed code zero.
- The secondary analysis uses the original three seeds and seven additional seeds (101, 103, 107, 109, 113, 127 and 131). The training seed changes initial weights and minibatch order. Within each seed, the four-layer CNN and each hybrid share the same encoder. Each is evaluated separately after validation-based model selection. No seed is selected by test performance. The added seeds are excluded from the primary ensemble.
- The sample variance uses divisor n − 1. The training-seed interval for a paired mean is the mean of the within-seed differences plus or minus the Student t critical value times their sample SD divided by √n. For Table 10, n = 10 and degrees of freedom = 9. The intervals are approximate and conditional on the fixed dataset. Extra statistics for subsets of three and seven are descriptive. Exact reruns are excluded from the seed count.
- Primary 95% confidence intervals use the 2.5th and 97.5th percentiles of 2,000 paired resamples of 20 complete test batches. The batch bootstrap seed is 5747. No model is retrained inside the bootstrap. The 100 within-batch descriptor permutations use seed 83116. These checks address different sources of uncertainty. They cannot quantify transfer to real orchards.

## File guide

| Location | Contents |
| --- | --- |
| logs/ and repeat_logs/ | Run A and run B records. The environment file gives the source-file hashes. The stages file records the command, UTC times, elapsed seconds and exit code. Standard output and error are captured in each stage log. A plotting log may be empty after successful execution. |
| logs/epochs/ and repeat_logs/epochs/ | One CSV per encoder and seed. Each file contains 40 epochs, mean training binary cross-entropy measured on minibatches before gradient updates, validation mAP of the temporary head, best epoch so far and cumulative training seconds. The loss uses a numerical floor of 10⁻¹⁵ for logging only. |
| checks/ | Hashes of the 11 original CSV files, bootstrap multiplicities and scores per draw, execution comparison and verification output. |
| data/manifest.csv and data/projections.npz | Identical row order. The x array holds normalised 64 × 64 projections, h and g the local and global descriptors, and y the pulp and kernel indicators. The split, lot and condition fields identify the experimental unit. An amplitude draw exists even when its signal is switched off. These draws and target masks are never predictors. |
| data/counts.csv | Table 3. The two header rows identify the pulp and kernel combination. Use only nominal projections for counting distinct objects. |
| data/deep_*.npz and data/shallow_*.npz | State of the selected encoder, temporary head, full validation mAP history and chosen epoch. The checkpoint summary is in data/checkpoints.csv. |
| data/tuning.csv and data/extra_tuning.csv | Validation results at each trial value of the inverse penalty, selected value and single-fit threshold. Target 0 denotes pulp and target 1 denotes kernel. |
| data/predictions.csv and data/extra_predictions.csv | Per-seed validation and test scores for the original and supplementary seeds. Join by model, seed, object identifier and projection condition. |
| data/ensemble.csv | Locked thresholds and per-object scores for the primary models only. Each object has a nominal and a reduced-count condition. |
| data/summary.csv, by_target.csv and intervals.csv | Tables 6–9. AP in summary.csv denotes equally weighted mAP. Table 7 can be reconstructed with code/audit.py. |
| data/by_seed.csv, amplitudes.csv and correspondence.csv | Original single-fit AP, findings by perturbation strength and within-batch shuffle tests. Permutation 0 preserves the true pairing. |
| data/paired_mAP.csv, seed_scores.csv and seed_statistics.csv | Table 10 and supplementary seed summaries for six learned variants. Rows with n = 3, 7 and 10 denote the initial seeds, added seeds and full set respectively. These groups overlap with the full set. |
| figs/ and references.csv | PNG and PDF numerical figures, a static architecture diagram in SVG and PNG, and the numbered bibliography with DOI and supplementary access links. |

The model keys are Handcrafted (20 local descriptors), Shallow (two convolutions), CNN (four convolutions), Intensity and Geometry (CNN with only the indicated descriptor group), Global (CNN with 20 globally referenced measurements) and Hybrid (CNN with 20 locally referenced measurements). The training and analysis scripts are designed for this simulation. Applying them to physical fruit would require independent reference labels, an estimated silhouette and external validation.

## Supplementary Figure S1

Run `python plot_training.py` to draw the learning curves from the 20 CSV files in logs/epochs/. The figure displays every seed, the median, the interquartile range and the validation-selected checkpoints. The validation curves are for the temporary training heads. Test predictions from the final logistic heads are kept separate. Six of the ten shallow encoders peaked at epoch 40, so a larger training budget could affect that comparison.
