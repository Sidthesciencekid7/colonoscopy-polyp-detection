# Demo script (3 minutes)

> Research prototype exploring decision support. Not a diagnostic tool and not an approved medical device. It has not been clinically validated. It can miss polyps and flag things that are not polyps. Do not use it for patient care or any medical decision.

## Before the demo (checklist)

- [ ] Close heavy programs (games, video calls, extra browser tabs, anything training or processing images).
- [ ] Plug in the power. In Windows Settings, search "power mode" and pick **Best performance**. Battery power makes it much slower.
- [ ] Masked clips exist in `polyp\outputs\demo_clips\`. Use **only** those, never the originals.
- [ ] Watch each masked clip from start to finish before showing it. Check that no date or time is visible.
- [ ] The model is in `polyp\models\` and `polyp\models\model_info.json` is there.
- [ ] The numbers below still match `polyp\outputs\evaluation\metrics.json` (rerun `polyp/evaluate.py` if the model changed).
- [ ] Open a terminal in the project folder and start the app:

      polyp\.venv\Scripts\python -m shiny run polyp/app.py --host 127.0.0.1 --port 8000

- [ ] **Backup:** open <http://127.0.0.1:8000> in a browser tab. Click **Browse...**, choose clip 1, click **Run analysis** and wait until it says "Analysis finished" (or shows its result). Click the **Report** tab, then **Download report (HTML)**. Leave this tab open and **do not reload it**.
- [ ] Open a second tab with the same address. This is the one you present.
- [ ] Open a second terminal in the project folder. Paste this, but do not press Enter yet:

      polyp\.venv\Scripts\python polyp/live.py polyp\outputs\demo_clips\1_main_single_polyp.mp4

- [ ] Try the whole demo once with a timer.

## Script

| Time | Do | Say |
|---|---|---|
| 0:00 | Show the **Analyse** tab. Point at the notice at the top. | "This is a research prototype, not a diagnostic tool. It outlines areas in colonoscopy video that may be polyps. It can miss polyps and it can flag things that are not polyps." |
| 0:20 | Click **Browse...**, open `polyp\outputs\demo_clips\`, double-click `1_main_single_polyp.mp4`. Click **Run analysis**. | "The video stays on this laptop. There is no GPU. The date and time burned into the clip are covered." |
| 0:35 | Point at the list of steps and the progress bar. | "It checks every second frame. A region is flagged only if it is found in 5 of 8 checked frames in a row, to cut down on flicker. The model is YOLO11n-seg, trained on public still images." |
| 1:10 | When it finishes, click **Review**. Clip 1 takes 25 to 29 s, up to 45 s on a busy laptop. If it is still running at 1:10, switch to the backup tab. | "Here is the video with outlines, and the list of flagged regions." |
| 1:20 | Play the video. Click a row in the table. | "Selecting a row jumps to that moment. The number is the model's confidence score. It is not the probability that this is a polyp. These two flags look like the same polyp seen twice. The number of flags is not a polyp count." |
| 1:45 | Point at the "Image quality warning (uncalibrated)" box. | "It also warns about blur and glare. These warnings are not calibrated yet." |
| 1:55 | Click **Report**, then **Download report (HTML)**. Open the file. The report has no credit line: show it on a slide or read it out. | "The report has a snapshot, time and confidence score for each flagged region, with the same warning." |
| 2:15 | Go to the second terminal. Say the line first, then press **Enter**. Wait for the window. After about 20 seconds press **Q**. | "This live view shows about 10 frames a second and drops more than half of the frames. Dropped frames are not analysed." |
| 2:40 | Back to the browser. | "In an internal test, same source as training, not external or clinical validation: mean Dice 0.88, sensitivity 0.84, 4.4 false alarms per 100 normal images. Our target, Dice at least 0.80 on validation images from that source, was met at 0.91." |
| 2:55 | Show the credit line. | "Thank you. The video is from HyperKvasir." |

If clip 1 flags nothing, say: "No regions flagged. This does not mean no polyp is present." Do not rerun with a lower threshold just to get an outline without saying so.

The model takes a few seconds to load before the live window appears. If it has not appeared after 20 seconds, skip the live view.

### Measured numbers

| What to say | Where in `polyp\outputs\evaluation\metrics.json` | Value |
|---|---|---|
| Mean Dice (internal test, 150 images) | `test_polyp` > `mean_dice` > `value` | 0.882 |
| Polyp sensitivity, IoU 0.5 or more (internal test) | `test_polyp` > `polyp_sensitivity` > `value` | 0.844 (141 of 167 polyps) |
| False alarms per 100 normal images (internal test) | `test_normal` > `false_alarms_per_100_images` | 4.4 (23 of 526) |
| Mean Dice (validation, optimistic: threshold chosen on these images) | `validation` > `local` > `mean_dice` > `value` | 0.912 (141 images), target of at least 0.80 met |
| Model alone, images per second (frame cleaning not included) | `speed` > `model_only` > `fps` | 16.0 |
| Full pipeline, video frames per second on clip 1 (the model reads every 2nd frame, so about 8 model runs a second) | `speed` > `full_pipeline` > `fps` | 16.0, target of at least 10 met |

Whenever you quote a video speed, say that the model reads every 2nd frame: 18 FPS is about 9 model runs a second. Other runs on clip 1 gave 17 to 19 FPS on a quiet laptop and 10 to 12 when busy.

## If something goes wrong: sample mode

Use this if the model is missing or invalid, or the analysis fails.

1. On the **Analyse** tab, choose the clip if it is not chosen already.
2. Tick **Sample mode: made-up example output, no model used**.
3. Click **Run analysis**, then show **Review** and **Report** as above.
4. Say clearly, before showing results: **"This is SAMPLE DATA. The outlines and scores are made up. No model has looked at this video."**
5. Skip the live view (it has no sample mode) and give no numbers as if they belonged to this run.

In sample mode, change the end of the credit line to: "Changes: converted, date and time masked, made-up sample outlines added." For clip 4 in sample mode: "Changes: converted, made-up sample outlines added."

If the app will not start at all, open the report you downloaded earlier.

## Likely questions, honest answers

| Question | Answer |
|---|---|
| Can a doctor use this? | No. It is a research prototype. It has no clinical validation and no approval. |
| How accurate is it? | In the internal test: mean Dice 0.882 (150 images), sensitivity 0.844 (141 of 167 polyps), 4.4 false alarms per 100 normal images (23 of 526). Same source as training, so probably optimistic, and not external or clinical validation. Very simple picture features partly separate the classes (up to 0.74 AUC from a small thumbnail; 0.5 is none). Part may be real anatomy, and the model may be using such cues, so results could be flattering. No clinician reviewed the normals. |
| Was it tested on other hospitals' data? | No. There is no external test. |
| Has it seen this clip before? | The clip comes from the same data collection as the training images. Look-alike images were removed by an automatic check, but patient overlap with the training normals can't be ruled out. So the clip is not proof that it works on new data. Clip 4 comes from the same recording as some HyperKvasir images: the matching images were kept out of the data, but it must not be presented as unseen data. |
| Does it see the whole picture? | No. A standard frame shape hides about 12-15% of the view on the demo clips. Frames with a lower-left box also lose that corner (about 23% hidden in total on clip 4). Overlay text is painted over. Polyps in those parts can be missed. |
| Why is there a flag near the covered date? | The black date mask is inside the picture and the training pictures have nothing like it there, so it can cause false flags. |
| Does it find all polyps? | No. It can miss polyps, especially flat or small ones or in poor views. |
| Why ten flags for four polyps? | A flag is a tracked region, not a polyp. One polyp can be flagged again after the view changes, and some flags may be false. |
| Which kinds does it miss? | Small ones most: in the internal test it found 28 of 43 small polyps (under 5% of the picture). |
| Does it find cancer? | No. It only flags areas that may be polyps. |
| Can it measure polyp size? | No. The video has no scale. |
| What about patient data? | It uses public research data. Training images went to a private Kaggle dataset. Videos are processed on this laptop and not uploaded. Outputs stay until deleted by hand. |
| Why do the live view and the app differ? | The live view cannot look ahead and drops frames to keep up. |
| Could this be sold? | Not as a product as it stands. The datasets' terms restrict commercial use, Ultralytics asks for an Enterprise licence for commercial or closed-source use, and use on patients would need medical device approval. AGPL-3.0 itself does not forbid selling. |

## Words to avoid

| Do not say | Say instead |
|---|---|
| diagnoses, diagnostic, clinical tool | research prototype |
| detects all polyps, finds cancer | outlines areas that may be polyps |
| confirmed polyp, benign, malignant | possible polyp, flagged region |
| probability of a polyp, accuracy (of one finding) | model confidence score |
| no polyps, normal, clear | No regions flagged. This does not mean no polyp is present. |
| bowel prep score, the exam was adequate | image quality warning (uncalibrated) |
| clinically validated, approved, reduces missed cancers, real-time help for doctors | the measured result, naming the dataset and unit |

## Credit line (show on screen or slide)

> Video: HyperKvasir (Borgli et al., Sci Data 7:283, 2020, doi:10.1038/s41597-020-00622-y), https://osf.io/mh9sj/, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Changes: converted, date and time masked, model outlines added.

If you show clip 4, end it with: "Changes: converted, position box covered, model outlines added."

Also cite Kvasir-SEG on the slide: Jha et al., "Kvasir-SEG: a segmented polyp dataset", MultiMedia Modeling, 2020.
