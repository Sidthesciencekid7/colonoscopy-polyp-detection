# Safety and licence notes: polyp detection prototype

Updated 2026-12-28 (licence and evidence sources read 2026-12-26). A research and education project, not a competition. No launch country set, so regulation is brief. Not legal or clinical advice. Levels: **MUST** (fix before the step named), **SHOULD**, **NOTE**.

## Stop list
1. **MUST, before any Kaggle upload:** training and validation images only. No test images and no CVC-ClinicDB files (not used, not approved), including inside zips.
2. **MUST, before showing a demo clip or output made from it:** mask the burned-in date and time and show the credit line (section 3).

## 1. Datasets

| | Kvasir-SEG | HyperKvasir labelled images |
|---|---|---|
| Terms | "restricted for research and educational purposes"; commercial use "forbidden without prior written permission" [1] | GitHub: "research and educational purposes"; "competitions and commercial purposes needs prior written permission" [2]. Paper: CC BY 4.0 [3] |
| Commercial use | Written permission | Sources conflict; assume permission needed |
| Private Kaggle copy (**our reading**) | Terms silent; probably acceptable for research | Probably acceptable for research |

- **NOTE (Kaggle):** you confirm you have the rights to what you upload and grant Kaggle a licence [4]. Keep the dataset and notebook private, with no collaborators.
- Trained weights were published without asking Simula first. Whether the datasets' terms limit a model trained on their images is unresolved.
- **MUST:** keep dataset images and notebook image outputs out of the repo; clear `train.ipynb` outputs before publishing.
- **Cite** in README, reports and slides: Jha et al., "Kvasir-SEG: a segmented polyp dataset", MultiMedia Modeling, 2020, 451-462; Borgli et al., "HyperKvasir", Sci Data 7:283 (2020), doi:10.1038/s41597-020-00622-y.

## 2. Ultralytics YOLO11 (AGPL-3.0)
- AGPL-3.0 [5]. Private use is unconditional; giving out copies, or letting network users use a modified version, carries source obligations [6]. Ultralytics says commercial, closed-source and internal company use need an Enterprise licence [7], and that trained models are AGPL-3.0 by default [8]; how far that reaches weights is legally unsettled.
- **MUST:** release shared code, app or weights under AGPL-3.0 with source.
- **NOTE (commercial):** get a lawyer. Enterprise does not clear dataset rights.

## 3. Demo clips
**Source confirmed for all four:** HyperKvasir labelled videos, OSF project mh9sj [11]. Each local file matches one OSF file on SHA-256, MD5 and byte size. Only public listings were fetched; comparison was local.

| Local name | OSF file (under `labeled-videos/lower-gi-tract/`) | Bytes | OSF label (`video-labels.csv`) |
|---|---|---|---|
| 1_main_single_polyp.avi | `pathological-findings/polyps/344e28c1-90cc-4f7f-afa9-165e1688840f.avi` | 20,162,560 | polyps |
| 2_hard_four_polyps.avi | `pathological-findings/polyps/ced5f4a7-a68a-4133-be88-2f1f6dd1ea1b.avi` | 22,084,608 | polyps, "4 polyps" |
| 3_normal_colon.avi | `quality-of-mucosal-view/BBPS-2-3/da5d2629-3a74-4ec0-9ace-57dbc6ebddad.avi` | 21,263,360 | BBPS 2-3, normal mucosa |
| 4_poor_prep.avi | `quality-of-mucosal-view/BBPS-0-1/90c830f5-0658-49db-a481-22beb5d3d11a.avi` | 14,774,272 | BBPS 0-1 (BBPS 1) |

### Terms for a public, non-competition demo
- OSF `license.txt` and the paper give CC BY 4.0 [3][11]: showing and adapting allowed with credit, a licence link and a note of changes. GitHub adds "research and educational purposes" [2]; a non-commercial demo fits both. Commercial use or a competition needs rechecking.
- **MUST show with the clips, and in reports or slides using their frames** (drop anything that is not true of what is shown):
  > Video: HyperKvasir (Borgli et al., Sci Data 7:283, 2020, doi:10.1038/s41597-020-00622-y), https://osf.io/mh9sj/, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Changes: converted, date and time masked, model outlines added.

  The ending above is for clips 1 to 3. The others:
  - Clip 4 (shows no date or time): "Changes: converted, position box covered, model outlines added."
  - Sample mode, clips 1 to 3: "Changes: converted, date and time masked, made-up sample outlines added."
  - Sample mode, clip 4: "Changes: converted, made-up sample outlines added."

### Burned-in text
No names, ID numbers or hospital name seen. Clips 1 to 3 show a date, time or elapsed time and processor codes in a left block (about x 48-200, y 165-265 of 720x576); clip 4 does not. Visible dates can help identify a person when combined with other knowledge, although the paper calls the data "fully anonymous" [3].

- **MUST (our precaution):** show only the masked copies (`polyp/mask_demo.py`). The app and live view do not mask the date and time.
- Checked by sampling frames every 0.5 s, not every frame. **SHOULD:** a person watches each clip once before the demo.
- **MUST, when presenting:** do not present clip 4 as unseen data. It shares a recording with some HyperKvasir images; the matches found by an automatic check were kept out of the data.
- **SHOULD:** do not present any of the clips as unseen-data evidence (section 5).
- **NOTE:** keep clips and frames out of git and off online services.

## 4. Wording rules

| Use | Avoid |
|---|---|
| "research prototype" | "diagnoses", "diagnostic", "clinical tool" |
| "outlines areas that may be polyps" | "detects all polyps", "finds cancer" |
| "possible polyp", "flagged region" | "confirmed polyp", "benign", "malignant" |
| "model confidence score" | "probability of a polyp", "accuracy" (for one finding) |
| "No regions flagged. This does not mean no polyp is present." | "No polyps", "normal", "clear" |
| "image quality warning (uncalibrated)" | "bowel prep score", "exam was adequate" |
| Measured results, naming dataset and unit | "clinically validated", "FDA/CE approved", "reduces missed cancers", "real-time assistance for doctors" |

**MUST** show this text in the app (every tab) and in the downloaded report:

> Research prototype exploring decision support. Not a diagnostic tool and not an approved medical device. It has not been clinically validated. It can miss polyps and flag things that are not polyps. Do not use it for patient care or any medical decision.

- **MUST:** keep "SAMPLE DATA" on all fake-mode screens and reports. Never quote a metric that `evaluate.py` did not produce.
- **NOTE:** software that flags suspected lesions in colonoscopy video is regulated as a device in the US (example: GI Genius, De Novo DEN200055 [9]). A disclaimer does not change that for a product meant for clinical use. Get regulatory advice before any pilot with patients.

## 5. Limits to state in the demo (SHOULD)

About this project:
- **Internal test only.** Test images come from the same source as training. No external test (CVC-ClinicDB dropped), no clinical validation.
- **Demo clips are not unseen evidence.** They come from the same collection as the training normals; patient overlap cannot be ruled out. Clip 4 also shares a recording with some HyperKvasir images; the matches found by an automatic check were kept out of the data, which does not make the clip unseen.
- **Parts of the frame are hidden.** The model sees a cleaned picture: a standard eight-sided frame shape (hides about 12-15% of the view on the demo clips), overlay text painted over and, only for frames that have a box there, a standard lower-left area blacked out (about 23% hidden in total on demo clip 4). A polyp in a hidden part can be missed. The black date mask on the demo clips is visible to the model and may cause false flags. Image quality warnings are measured on the cleaned picture. Checked 2026-12-27: the app and live view call the same cleaning function as data preparation; on the one picture compared, the model input differed only through JPEG compression.
- **A picture cue remains.** On the final data package a simple classifier separates polyp from normal pictures with an AUC of up to 0.74 (small thumbnail, 95% interval 0.69 to 0.80), 0.66 from the border, 0.64 from black areas and 0.56 from file size (0.5 is none). Part of this may be real anatomy. The model might use such cues, and internal results might look better than they should.
- **Normals not clinically reviewed.** Normal images with possible raised lesions were removed after screening by an AI assistant, not by a clinician. Some removals or keeps may be wrong, and false-alarm figures may be optimistic.
- **Quality warnings are uncalibrated.** No warning does not mean the view was good.
- **The number of flagged regions is not a polyp count.** Clip 2 gives 10 flags and its label says 4 polyps; clip 1 flags what looks like one polyp twice.
- **The date mask hides part of clip 2.** One region flagged in the original is not flagged in the masked copy. The mask stays, to protect privacy.
- **Small polyps are missed more often.** Internal test: 28 of 43 small polyps found, against 79 of 85 medium ones.
- **Dice is scored on the cleaned picture,** so polyp areas hidden by cleaning do not count against the model.
- **On-screen markers remain.** At least 14 held-out pictures still show a small marker; its effect was not measured.
- **Speed counts all video frames,** and the model reads every 2nd one.

From published work (other models and data):
- Trained on still images; expect weaker video results. One study: per-image sensitivity 96.7% and 90.2% on two still sets, 87.7% on video [12].
- Kvasir-SEG comes from one Norwegian hospital trust [13]. In a multi-centre study the best Dice on an unseen centre fell from 0.82 (single frames) to 0.65 (sequences) [10].
- Public sets often have few negative frames and short polyp clips [14], so real-procedure false alarms and misses are not measured.
- Flat or serrated lesions may be missed [15]; small polyps scored much lower in one study [10].
- Blur, stool, bleeding and folds are plausible causes of failure (authors' explanation, not a controlled test) [12].

## Sources
1. https://datasets.simula.no/kvasir-seg/
2. https://github.com/simula/hyper-kvasir
3. https://pmc.ncbi.nlm.nih.gov/articles/PMC7455694/
4. https://www.kaggle.com/terms (read through a text renderer; recheck in a browser)
5. https://raw.githubusercontent.com/ultralytics/ultralytics/main/LICENSE
6. https://raw.githubusercontent.com/spdx/license-list-data/main/text/AGPL-3.0-only.txt
7. https://www.ultralytics.com/license
8. https://docs.ultralytics.com/help/contributing/
9. https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfpmn/denovo.cfm?id=DEN200055
10. https://pmc.ncbi.nlm.nih.gov/articles/PMC9902556/
11. https://osf.io/mh9sj/ (files and hashes: https://api.osf.io/v2/nodes/mh9sj/files/osfstorage/; includes `license.txt` and `labeled-videos/video-labels.csv`)
12. https://pmc.ncbi.nlm.nih.gov/articles/PMC7239848/
13. https://ar5iv.labs.arxiv.org/html/1911.07069
14. https://pmc.ncbi.nlm.nih.gov/articles/PMC11127922/
15. https://pmc.ncbi.nlm.nih.gov/articles/PMC12887334/ (narrative review)
