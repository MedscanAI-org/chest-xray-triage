# Offline chest X-ray triage on a phone, with a built-in forward-only explanation

Research code for a chest X-ray classifier that runs offline on a phone and returns, next to its 17 outputs, a heat map computed in the forward pass.

**Research prototype. Not a medical device. Not for clinical use.**

## What is here

| Folder | Contents |
|---|---|
| `rebuild/` | Data preparation for the four public datasets, the training script (`train.py`, every experiment is a flag), distillation, the explanation comparison (`xai_compare.py`) and the Core ML export. `EXPERIMENTS.md` lists the settings of every run. |
| `paper/` | The statistics behind the paper's tables: bootstrap intervals, thresholds fixed on validation and applied to the test sets, paired tests for the explanation methods. |
| `phone-demo/` | SwiftUI source of the iPhone app, including the phone-versus-server check. |
| `web-demo/` | A Gradio page that runs the model on a server behind a password, and a server install script. |

## What is not here, and why

- **No trained weights.** The model was trained on datasets released for non-commercial research (CheXpert, VinDr-CXR). Their terms do not allow the trained model to be distributed, so no checkpoint or exported model is published. To run the apps you have to train your own model with `rebuild/train.py`.
- **No data.** Obtain each dataset from its publisher and accept its terms yourself: NIH ChestX-ray14 (NIH Clinical Center), CheXpert (Stanford AIMI, research use agreement), VinDr-CXR (PhysioNet, credentialed access), Shenzhen and Montgomery (US National Library of Medicine).
- **No sample images** in the phone app, for the same reason. Put your own under `Resources/Samples/` and the model under `Resources/Model/`.

## Results in one table

One-time evaluation on the test sets, thresholds fixed on validation data. Details and limitations are in the paper.

| Output, test set | AUC (95% CI) | Sensitivity | Specificity |
|---|---|---|---|
| Normal versus not-normal, VinDr-CXR (2,999 images, radiologist consensus) | 0.912 (0.899 to 0.924) | 69.4% | 95.9% |
| Normal versus not-normal, NIH (report-derived labels) | 0.754 (0.748 to 0.760) | 92.4% | 42.6% |
| Tuberculosis versus healthy, Shenzhen and Montgomery (120 images) | 0.985 (0.965 to 0.998) | 94.9% | 98.4% |

Explanation methods on 984 radiologist boxes (hit rate): forward-only contribution map 58.4%, HiResCAM 59.0%, Grad-CAM 41.9%. On an iPhone 17 Pro the full model with the heat-map output reads an X-ray in about 0.6 seconds.

This is not accurate enough for triage. The limit is radiologist-read data from the intended setting, not the model design.

## Reproducing

1. Prepare the data with the `rebuild/prep_*.py` scripts (paths at the top of each).
2. Train: see `rebuild/EXPERIMENTS.md`, run 15 for the final model.
3. Evaluate once on the test sets with `--evalonly 1 --eval test`, then run the scripts in `paper/`.
4. Compare explanation methods with `rebuild/xai_compare.py` (needs `BBox_List_2017.csv` from NIH).
5. Export for the phone with `rebuild/export_coreml_heat.py`.

The backbone is RAD-DINO (`microsoft/rad-dino`); check its licence and model card before any use beyond research.

## How this code was written

Most of this code was written, and the experiments run, by an AI system (Claude, Anthropic) under the direction of the author, who set the aims and the evaluation rules and reviewed the results. Treat it as research code: read it before you rely on it.

## Licence and contact

Code: Apache License 2.0, copyright Asterisk GmbH (MedscanAI is a brand of Asterisk GmbH). The licence does not extend to any dataset or model weights.

Contact: h.agrawal@medscanai.de. Issues and pull requests are welcome.
