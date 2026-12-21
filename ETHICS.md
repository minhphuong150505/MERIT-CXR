# Ethics, Intended Use and Data Governance

## 1. Intended use

MERIT-CXR is **research code** produced for an undergraduate thesis. It studies chest X-ray abnormality classification
and FINDINGS report generation on MIMIC-CXR-JPG.

- **Not a medical device.** It has no regulatory clearance or approval, and it is not validated for clinical use.
- **Not for clinical decisions.** Outputs must not be used for diagnosis, triage, treatment or any patient-facing
  purpose. That includes use as a "second reader" and use inside a research study that affects patient care.
- **For** methodological research by people who are themselves authorised to access the underlying data (section 3).

Two upstream terms forbid clinical deployment independently of this document:
- The Stage-2 language model, MedGemma, is governed by the
  [Health AI Developer Foundations Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms).
  Those terms define "Clinical Use" as any use in diagnosis or treatment of patients, including as part of a research
  study.
- The [HAI-DEF Prohibited Use Policy](https://developers.google.com/health-ai-developer-foundations/prohibited-use-policy)
  also applies to any derivative.

## 2. Known limitations that matter for safety

Generated reports can be fluent and still wrong. Measured on the MIMIC-CXR test split (details in `README.md` and
`docs/results/results.md`):

- **Accuracy.** CheXbert micro F1-14 of the reported Stage-2 model is about 0.56. Findings are both missed and invented.
- **Rare findings.** Detection is weak for rare or small findings, e.g. Fracture, Pleural Other and Enlarged
  Cardiomediastinum.
- **Context inputs.** Stage 2 also reads the clinical indication and the patient's previous FINDINGS. A report can
  therefore repeat a prior finding that is no longer present.
- **Generalisation.** All results come from one dataset, collected at one US hospital (Beth Israel Deaconess Medical
  Center). Performance on other hospitals, scanners, populations or paediatric patients is unknown.
- **Label noise.** Training labels come from an automatic report labeler, not from image-level radiologist annotation.
  An audit on the test split found that about a quarter of apparent model misses were labeler errors.
- **Fairness.** No subgroup analysis has been done, by sex, age, race/ethnicity, insurance or device. Performance
  differences between groups have not been measured and cannot be ruled out.
- **Variance.** Full runs are single-seed. Differences smaller than the measured seed-noise bars are not evidence of
  improvement.

## 3. Data governance

MIMIC-CXR, MIMIC-CXR-JPG and MS-CXR are credentialed PhysioNet datasets. They are used under the
[PhysioNet Credentialed Health Data License 1.5.0](https://physionet.org/content/mimic-cxr-jpg/view-license/2.1.0/) and
[Data Use Agreement 1.5.0](https://physionet.org/content/mimic-cxr-jpg/view-dua/2.1.0/). The data are de-identified under
HIPAA Safe Harbor. Access requires completed human-subjects research training and a signed DUA. Each person running this
code must hold their own credentialed access; access cannot be shared.

Rules this project follows, which anyone using the code must follow too:

1. **No redistribution.** This repository contains no images, report text, split CSVs, feature caches, prediction files,
   segmentation masks or model weights derived from the data. `.gitignore`, a pre-commit notebook-privacy hook
   (`scripts/check_notebook_privacy.py`) and review keep it that way. Trained checkpoints and Stage-2 adapters are
   derivatives of the data and are **not** published, including as a Kaggle Dataset or under an open-data licence.
2. **No identifiers in shared material.** Documentation, issues, logs, handoff notes and commit messages must not
   contain `subject_id`, `study_id`, `dicom_id`, real image paths or report text. Shared results are aggregates only.
3. **No re-identification.** No attempt is made, or may be made, to identify any patient or to link the data with other
   sources.
4. **No third-party online services for the data.** Following PhysioNet's guidance
   ["Use of MIMIC Data with Large Language Models and Online Services"](https://physionet.org/news/post/llm-responsible-use)
   (2025-09-24), MIMIC data and derivatives are processed only on locally controlled machines. MedGemma, CheXbert and every
   encoder run locally. Report text, images and per-study outputs are never sent to hosted LLM APIs or other online
   services. AI coding assistants used in development are subject to the same rule. They may work on source code and
   aggregate numbers. They must not be given images, report text or per-study records.
5. **Storage.** Data and derivatives stay on access-controlled local disks of the training machine. Generated reports,
   explanation overlays and prediction files are written outside the repository tree.

## 4. Access to the live demo

The live demo runs a model trained on MIMIC-CXR (PhysioNet Credentialed Health Data Use Agreement) with a report generator
built on MedGemma (Health AI Developer Foundations terms). It is therefore not a public service.

- **Invitation only.** Live inference requires a personal invite code. Codes are issued to the thesis advisor and committee,
  team members and reviewers, one code per person, each with an expiry, and can be revoked individually. Codes carry
  neutral labels (for example `reviewer-1`), never real names, so anonymous reviewers stay anonymous. Visitors without a
  code see only the illustrative cases, which contain no MIMIC-CXR data.
- **Stored data.** The demo stores a keyed hash of each code, its label, its dates and usage counts per label. It stores no
  raw code, no client IP address and no uploaded image, report or heatmap.
- **Terms before use.** Before the first upload each session accepts research-only terms: no diagnosis, treatment,
  triage or screening, and no identifiable images, with links to the HAI-DEF Terms of Use and Prohibited Use Policy. The
  terms version and consent time are recorded for the session.
- **Marked output.** Every live findings table, report and Grad-CAM overlay is labelled "RESEARCH OUTPUT – NOT FOR
  CLINICAL USE"; the overlay label is burnt into the image. The page offers no copy, download or PDF function.
- **External image review.** The consent text names the provider that checks view and orientation and states that only
  normalized pixels, without file metadata, are sent to it. The live service does not start unless that provider is named.

## 5. Reporting practice

- Results are selected on the validation split. The test split is read once per pre-declared comparison.
- Every comparison states its sample size, confidence interval and seed count.
- Claims are checked against measured seed-noise bars before they are made.
- Negative results are recorded rather than dropped (see `docs/handoff/`).
- Numbers produced under conditions different from the META-CXR paper are labelled as such. In particular, Stage-2 runs
  that use the indication and prior FINDINGS are not a like-for-like comparison with the paper.

## 6. Contact

Questions about responsible use, or a report of a possible data-handling problem, can be raised through this
repository's issue tracker. Do **not** include any patient data in an issue.
