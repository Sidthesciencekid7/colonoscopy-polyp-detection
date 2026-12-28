# Polyp review prototype

> Research prototype exploring decision support. Not a diagnostic tool and not an approved medical device. It has not been clinically validated. It can miss polyps and flag things that are not polyps. Do not use it for patient care or any medical decision.

## Intended use
Research and education: studying polyp segmentation on recorded, public colonoscopy video. It has no medical purpose.

**Out of scope** (not designed or tested for; this note does not change the licence): use during a procedure; connection to an endoscope, capture card or camera pointed at a patient; diagnosis, screening, triage or describing what kind of lesion something is; any decision about a person; identifiable patient data; clinical products.

A research and education project. It is not a competition entry.

## What it does

You give it a colonoscopy video clip. It runs on your own computer (no GPU needed) and:

- outlines areas that may be polyps ("possible polyp")
- shows an image quality warning when a frame looks blurry, has glare or shows no picture (uncalibrated)
- lists the flagged regions, and clicking one jumps to that moment in the video
- makes a downloadable HTML report with a snapshot, time and model confidence score

A region is flagged only if the model finds it in at least 5 of 8 frames that it checks in a row. The model checks every 2nd frame.

A trained model is included in `polyp/models` (see its `MODEL_CARD.md`). Without it, the app can show **sample mode**: made-up examples, labelled SAMPLE DATA.

## Setup on Windows

All commands are for PowerShell, typed in the project's main folder (the one that contains `polyp`).

1. Install Python 3.13 from python.org.
2. Install ffmpeg, then **close the terminal and open a new one**:

       winget install Gyan.FFmpeg

3. Create a virtual environment (a private folder of Python packages) and install the packages:

       py -3.13 -m venv polyp\.venv
       polyp\.venv\Scripts\python -m pip install -r polyp\requirements.txt pytest==9.2.0

The download is large (it includes PyTorch).

## Which commands have been tried

Checked on the development laptop on 2026-12-27 and 2026-12-28:

| Command | How it was checked |
|---|---|
| Start the app | Tested in headless Edge with the real model on clips 1, 3 and 4: upload, run, review and report download. |
| Live view | Run with the real model (speed under Results). |
| Tests | Run, all 183 passed. |
| Evaluation | Run with the real model. |
| Demo copies (`mask_demo.py`), `preview.py` | Run, writing to a temporary folder. |
| `winget install` | **Not run** here (already installed). |
| `py -3.13 -m venv`, `pip install` | Run from scratch in a temporary folder (using packages pip had already downloaded); the app imported and all tests passed. |
| `extract.py`, `Expand-Archive` | Run on small made-up zips only, **not** on the real downloads or model zip. |
| `prepare.py` | **Not run** for this check. |
| Kaggle steps | The author ran the quick test (3 epochs) and the full run on 2026-12-28. |

## Run it

**The app** (in your browser):

    polyp\.venv\Scripts\python -m shiny run polyp/app.py --host 127.0.0.1 --port 8000

Open <http://127.0.0.1:8000>. Press Ctrl+C in the terminal to stop. Keep `127.0.0.1`, so that only your own computer can reach the app.

**Demo clips are not included.** Download the four HyperKvasir labelled videos from OSF (<https://osf.io/mh9sj/>), using the four paths in [docs/safety.md, section 3](../docs/safety.md#3-demo-clips). `mask_demo.py` expects them renamed to `1_main_single_polyp.avi`, `2_hard_four_polyps.avi`, `3_normal_colon.avi` and `4_poor_prep.avi`. Run it (below) to make the masked copies in `polyp\outputs\demo_clips\`.

**Live view** (a window that plays a video as the model looks at it; needs the model):

    polyp\.venv\Scripts\python polyp/live.py polyp\outputs\demo_clips\1_main_single_polyp.mp4

- Press **Q** or **Esc**, or close the window, to quit.
- `--conf 0.5` changes the minimum model confidence score.
- If your computer cannot keep up, frames are dropped so the video plays at normal speed. The window shows how many. **Dropped frames are not analysed.**
- There is no sample mode here.

**Tests:**

    polyp\.venv\Scripts\python -m pytest polyp/tests -q

**Evaluation** (needs the trained model and the prepared data):

    polyp\.venv\Scripts\python polyp/evaluate.py

It writes `metrics.json`, `report.txt` and the 5 worst cases to `polyp\outputs\evaluation\`. It refuses to run if the model or data is missing or does not match.

**Demo copies of the clips** (covers the burned-in date and time):

    polyp\.venv\Scripts\python polyp/mask_demo.py "C:\path\to\original\clips"

This only works with the four clips listed in `docs/safety.md`. Show only the masked copies. The app and live view do **not** mask anything themselves.

## Prepare the data and train on Kaggle

Do these in order. Read `docs/safety.md` first: the datasets have rules about how you may use them.

1. **Download** two datasets yourself and accept their terms:
   - Kvasir-SEG (polyp images with masks): <https://datasets.simula.no/kvasir-seg/>
   - HyperKvasir labelled images (used for normal images): <https://github.com/simula/hyper-kvasir>

   Do not use CVC-ClinicDB. It is not approved for this project.

2. **Unpack** them (change the two zip paths to where your downloads are; each target folder must be empty or not exist yet):

       polyp\.venv\Scripts\python -I polyp/data/extract.py "$HOME\Downloads\kvasir-seg.zip" polyp/data/raw/kvasir-seg
       polyp\.venv\Scripts\python -I polyp/data/extract.py "$HOME\Downloads\hyper-kvasir-labeled-images.zip" polyp/data/raw/hyper-kvasir cecum ileum retroflex-rectum bbps-2-3 bbps-0-1 impacted-stool

3. **Build the training data.** This takes a long time.

       polyp\.venv\Scripts\python polyp/data/prepare.py --clips "C:\path\to\original\clips"

   `--clips` removes dataset images that look like the demo clips. Without it, the saved list `polyp/data/demo_excluded.txt` is used.

   **After you upload the package (step 6), do not build the data again.** `evaluate.py` refuses a model whose dataset fingerprint differs from your local data.

4. **Look at the labels** (writes a picture of 20 examples to `polyp\data\previews\`):

       polyp\.venv\Scripts\python polyp/data/preview.py

5. **Check the upload file** `polyp\data\kaggle\polyp-dataset.zip`. It must hold training and validation images only: no test images, no CVC files.
6. On [kaggle.com](https://www.kaggle.com): **Datasets > New Dataset**, upload that zip (not the `processed` folder; Kaggle unpacks it). Set it to **Private**, with **no collaborators**.
7. **Code > New Notebook > File > Import Notebook**, and choose `polyp/training/train.ipynb`. Keep the notebook **Private**, with **no collaborators**.
8. **Add Input**: add your dataset.
9. In the notebook **Settings**: Accelerator **GPU T4 x2**, **Internet on** (Kaggle may ask for a phone number), Persistence **Files only** (this keeps files between editor sessions only, not in a saved version).
10. **Quick test:** leave `FULL_RUN = False` and press **Run All** (3 epochs). Every cell must finish without an error. Under section 5 of the notebook, check that the estimated worst case for 100 epochs is well within the 12-hour session limit (if Kaggle shows you a different limit, change `SESSION_LIMIT_HOURS` in the settings cell). Do not use this model.
11. **Full run:** set `FULL_RUN = True` and do **not** press Run All. Press **Save Version** and choose **Save & Run All (Commit)**. In the save dialog, open the advanced or accelerator settings and check that the **GPU** and the **internet** are on, then press **Save**. **Stop the editor session** (the power button), because an open editor also uses your weekly GPU hours. Do **not** cancel the version. You can close the browser.
12. The output appears only when the run has finished. Then open that version, go to its **Output** tab and download `polyp_model.zip`. (`polyp_model_SMOKE.zip` is only the quick test. Do not use it.) If the run stops before the end, pressing Run All again does not resume it: follow the notebook's first cell.

Menu names on Kaggle may have changed a little. Before you share or commit the notebook, **clear all its outputs**: they can show dataset images.

## Where the model zip goes

The released model is already in `polyp\models`. These steps are only for a model you train yourself.

Unzip your `polyp_model.zip` into the `polyp` folder. This replaces the released model:

    Expand-Archive -Force -Path "$HOME\Downloads\polyp_model.zip" -DestinationPath polyp

You should then have `polyp\models\` containing `best_openvino_model\`, `best.onnx` and `model_info.json`. Keep those files together. The zip from training also holds `models_416\`, a smaller, faster version. It is not included in this repository and was not measured on the internal test. To use it, change `"models"` to `"models_416"` in the `MODELS_DIR` line of `polyp/config.py`.

Then run the evaluation.

## Results

Measured on 2026-12-28 with the model at 640 px, reading every 2nd frame, at a confidence threshold of 0.35. The figures come from `polyp\outputs\evaluation\metrics.json` and `report.txt`, which `polyp/evaluate.py` writes. Ranges in brackets are 95% confidence intervals. They treat images and polyps as independent, so they are probably too narrow.

**Validation** (optimistic: the confidence threshold was chosen on these images)

| Measure | Result |
|---|---|
| Mean Dice (how well outlines overlap the labels; 1 is perfect), 141 images | 0.912 (0.883-0.936). The target of at least 0.80 was met. |
| False alarms per 100 normal images, 122 images | 3.3 (1.3-8.1), 4 of 122 |

**Internal test** (images held out from training, from the same source. This is not external or clinical validation.)

| Measure | Result |
|---|---|
| Mean Dice, 150 images | 0.882 (0.845-0.913) |
| Polyp sensitivity (share of polyps found, IoU 0.5 or more) | 0.844 (0.782-0.891), 141 of 167 polyps |
| False alarms per 100 normal images, 526 images | 4.4 (2.9-6.5), 23 of 526 |

| Polyp size (share of the picture, all polyps in the image together) | Images | Polyps found | Sensitivity | Mean Dice |
|---|---|---|---|---|
| Small (under 5%) | 33 | 28 of 43 | 0.651 (0.502-0.776) | 0.779 (0.659-0.881) |
| Medium (5-20%) | 81 | 79 of 85 | 0.929 (0.854-0.967) | 0.918 (0.884-0.944) |
| Large (over 20%) | 36 | 34 of 39 | 0.872 (0.733-0.944) | 0.895 (0.826-0.944) |

Failures cluster: 10 of the 26 missed polyps are in one image, and 14 of the 23 false alarms are near-identical views of one stool-like lump.

**Speed** on the development laptop (CPU only). These are video frames per second, but the model reads only every 2nd frame: 18 FPS is about 9 model runs a second.

These figures were measured on mains power. In one check on battery the app ran at 8.0 FPS, below the target of 10, and the live view at 0.9 to 4.1 FPS.

- Full pipeline, measured by `evaluate.py` on clip 1: 16.0 FPS (about 8 model runs a second). The target of at least 10 was met.
- Other runs on clip 1: 17 to 19 FPS with the laptop quiet, 10 to 12 when it was busy. One run of original clip 2 gave 8.5.
- Live view: about 10.5 frames shown per second, with about 58% of frames dropped.

## Known limits

- **Internal test only.** The test images come from the same source as the training images. This is not external validation. The datasets have no patient IDs, so one patient may be in both training and test.
- **Demo clips are not unseen evidence.** They come from the same data collection (same research group and hospital setting) as the training images. Clip 4 comes from the same recording as some HyperKvasir images. The matching images were kept out of the data, but clip 4 must not be presented as unseen data.
- **Trained on still images.** Expect weaker results on video. Few hospitals are represented. Flat, serrated or small polyps may be missed. No clinical validation.
- **Data doubts.** Very simple picture features partly separate polyp pictures from normal ones: AUC up to 0.74 from a small thumbnail, 0.66 from the border, 0.64 from black areas and 0.56 from file size (0.5 is no difference). Part of that may be real anatomy. The model may be using such cues, so results could be flattering. The normal images were screened for raised lesions by an AI assistant, not by a clinician.
- **Parts of the picture are hidden from the model.** Every frame is cropped to one standard eight-sided shape, which hides about 12-15% of the view on the demo clips. Frames that have a box in the lower left (the green position box, or a black one) also lose a standard lower-left area: about 23% is hidden in total on demo clip 4. Overlay text is painted over. A polyp in a hidden part can be missed. The video you watch is the source frame, with only the green box blacked out.
- **The date mask may cause false flags.** `mask_demo.py` covers the date and time with a black rectangle inside the picture. The training pictures have no such rectangle there, and the model sees it.
- **Image quality warnings are uncalibrated.** They are measured on the cleaned picture the model sees, so hidden parts neither raise nor hide them. The thresholds mark the blurriest 5% and most glaring 5% of the training stills, not a clinical judgement. Video differs from stills: on the demo clips, glare was flagged on 26-38% of checked frames in clips 1-3, and blur on 22% in clip 4. A frame without a warning may still be poor.
- **Partial videos.** If a video stops being readable part way, the app and live view warn you only when the file says how long it should be and the shortfall is more than half a second. The live view warns at the end of playback, and needs ffmpeg to do so. Some damaged files give no warning.
- **The live view differs from the app.** It cannot look ahead, so a region gets an outline only after it has been seen often enough. It drops frames on a slow computer, so a short-lived region may never be outlined. Its flagged regions can differ from the app's.
- **The number of flagged regions is not a polyp count.** One polyp can be flagged more than once. Clip 2 gives 10 flags, and its label says 4 polyps.
- **The date mask hides part of clip 2.** One region flagged in the original is not flagged in the masked copy.
- **Clip 4 has one probable false flag**, on stool or liquid.
- **Dice is scored on the cleaned picture**, so polyp areas hidden by cleaning do not count against the model.
- **Small on-screen markers remain.** At least 14 held-out pictures still show one. The effect has not been measured.
- No outline does not mean there is no polyp.

## Clean up by hand

The app keeps the results of every run until you delete them. They contain video frames.

- `polyp\outputs\` has one folder per run (named by date and time). Delete the ones you no longer need. Keep `demo_clips\` if you still need the masked copies.
- `polyp\outputs\evaluation\` contains dataset images (the worst cases).
- Reports you downloaded are in your Downloads folder.
- `polyp\data\` holds the datasets and copies of them.

The live view saves nothing. Never commit any of these files, and do not send clips or frames to online services.

## Data, credit and licence

**Dataset terms.** No dataset images or videos are in this repository. Kvasir-SEG is restricted to research and education, and commercial use needs written permission. HyperKvasir's GitHub page says the same for commercial and competition use, while its OSF record and paper state CC BY 4.0. Details: `docs/safety.md`.

**Citations** (include them in any report or slides):

- Jha D, Smedsrud PH, Riegler MA, Halvorsen P, de Lange T, Johansen D, Johansen HD. Kvasir-SEG: a segmented polyp dataset. MultiMedia Modeling, 2020, 451-462.
- Borgli H, Thambawita V, Smedsrud PH, Hicks S, et al. HyperKvasir, a comprehensive multi-class image and video dataset for gastrointestinal endoscopy. Sci Data 7:283 (2020). doi:10.1038/s41597-020-00622-y

**Demo clip credit** (show it with the clips and with pictures taken from them; remove "outlines added", "position box covered" or "masked" if not true):

> Video: HyperKvasir (Borgli et al., Sci Data 7:283, 2020, doi:10.1038/s41597-020-00622-y), https://osf.io/mh9sj/, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Changes: converted, date and time masked, model outlines added.

That line is for clips 1 to 3. Clip 4 shows no date or time, so end it with: "Changes: converted, position box covered, model outlines added."

**Licence.** Copyright (C) 2026 Sidthesciencekid7. This project is released under the GNU Affero General Public License v3.0 (see `LICENSE`), without any warranty. It uses Ultralytics YOLO11, also AGPL-3.0. AGPL-3.0 permits commercial use of this code. That does not give you any rights to the datasets, which have their own terms (above). The model in `polyp/models` was fine-tuned from Ultralytics YOLO11n-seg on 2026-12-28 and is released under AGPL-3.0. The training data's terms are listed above for your information; they are not an added condition of this licence. Their effect on a trained model is unresolved, so check them before any commercial use.
