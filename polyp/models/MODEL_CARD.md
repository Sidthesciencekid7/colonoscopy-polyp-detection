# Polyp segmentation model (research prototype)

Research prototype exploring decision support. Not a diagnostic tool and not an approved medical device. It has not been clinically validated. It can miss polyps and flag things that are not polyps. Do not use it for patient care or any medical decision.

**Model:** YOLO11n-seg (Ultralytics), one class, fine-tuned for 100 epochs on 2026-12-28. Licence: AGPL-3.0.

**Intended use:** research and education on recorded, public colonoscopy video.

**Out of scope** (not designed or tested for; this note does not change the licence): use during a procedure; connection to an endoscope, capture card or camera pointed at a patient; diagnosis, screening, triage or describing what kind of lesion something is; any decision about a person; identifiable patient data; clinical products.

**Training data:** Kvasir-SEG polyps (655 train, 141 validation) and HyperKvasir normal images (605 train, 122 validation). Cite:

- Jha D, Smedsrud PH, Riegler MA, Halvorsen P, de Lange T, Johansen D, Johansen HD. Kvasir-SEG: a segmented polyp dataset. MultiMedia Modeling, 2020, 451-462.
- Borgli H, Thambawita V, Smedsrud PH, Hicks S, et al. HyperKvasir, a comprehensive multi-class image and video dataset for gastrointestinal endoscopy. Sci Data 7:283 (2020). doi:10.1038/s41597-020-00622-y

**Internal test, same source as training, not external or clinical validation** (640 px, threshold 0.35): mean Dice 0.882 on 150 images; 141 of 167 polyps found (IoU 0.5); 4.4 false alarms per 100 normal images (526 images). Small polyps: 28 of 43.

**Limits:** still images only for these figures; no patient IDs, so patients may overlap between training and test; few centres; picture cues may flatter results; normal images not reviewed by a clinician; parts of each frame are hidden from the model; not measured on video or other hospitals' data.

**File safety:** loading a `.pt` file can run code. Only use a copy from this repository and check its SHA-256:

    9f3a3282614ce5b3cc3279c2197d08daea5f6e3b00afbcb21a78e7bd3d9e9268  best.pt

The app needs only the ONNX or OpenVINO files.
