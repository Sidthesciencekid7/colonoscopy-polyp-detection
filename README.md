# Polyp detection in colonoscopy video: research prototype

> Research prototype exploring decision support. Not a diagnostic tool and not an approved medical device. It has not been clinically validated. It can miss polyps and flag things that are not polyps. Do not use it for patient care or any medical decision.

A local web app and live view that outline possible polyps in recorded colonoscopy video, with image quality warnings and a downloadable report. It runs on a computer without a GPU. A research and education project.

## Intended use
Research and education: studying polyp segmentation on recorded, public colonoscopy video. It has no medical purpose.

**Out of scope** (not designed or tested for; this note does not change the licence): use during a procedure; connection to an endoscope, capture card or camera pointed at a patient; diagnosis, screening, triage or describing what kind of lesion something is; any decision about a person; identifiable patient data; clinical products.

## Results (internal test only)

Internal test on still images from the same source as training. **This is not external or clinical validation**, and results are probably optimistic. Measured at 640 px with a confidence threshold of 0.35.

| Measure | Result |
|---|---|
| Mean Dice, 150 polyp images | 0.882 |
| Polyp sensitivity (IoU 0.5 or more) | 0.844 (141 of 167 polyps) |
| Small polyps found | 28 of 43 |
| False alarms per 100 normal images, 526 images | 4.4 |

Confidence intervals, validation figures, speed and known limits: [polyp/README.md](polyp/README.md).

## Setup

See [polyp/README.md](polyp/README.md). The model and its card are in [polyp/models](polyp/models/MODEL_CARD.md).

## Data, credit and licence

- Jha D, Smedsrud PH, Riegler MA, Halvorsen P, de Lange T, Johansen D, Johansen HD. Kvasir-SEG: a segmented polyp dataset. MultiMedia Modeling, 2020, 451-462.
- Borgli H, Thambawita V, Smedsrud PH, Hicks S, et al. HyperKvasir, a comprehensive multi-class image and video dataset for gastrointestinal endoscopy. Sci Data 7:283 (2020). doi:10.1038/s41597-020-00622-y

**Dataset terms.** No dataset images or videos are in this repository. Kvasir-SEG is restricted to research and education, and commercial use needs written permission. HyperKvasir's GitHub page says the same for commercial and competition use, while its OSF record and paper state CC BY 4.0. Details: [docs/safety.md](docs/safety.md).

**Licence.** Copyright (C) 2026 Sidthesciencekid7. This project is released under the GNU Affero General Public License v3.0 (see `LICENSE`), without any warranty. It uses Ultralytics YOLO11, also AGPL-3.0. AGPL-3.0 permits commercial use of this code. That does not give you any rights to the datasets, which have their own terms (above). The model in `polyp/models` was fine-tuned from Ultralytics YOLO11n-seg on 2026-12-28 and is released under AGPL-3.0. The training data's terms are listed above for your information; they are not an added condition of this licence. Their effect on a trained model is unresolved, so check them before any commercial use.

Built with AI coding assistance.
