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

## 4. Reporting practice

- Results are selected on the validation split. The test split is read once per pre-declared comparison.
- Every comparison states its sample size, confidence interval and seed count.
- Claims are checked against measured seed-noise bars before they are made.
- Negative results are recorded rather than dropped (see `docs/handoff/`).
- Numbers produced under conditions different from the META-CXR paper are labelled as such. In particular, Stage-2 runs
  that use the indication and prior FINDINGS are not a like-for-like comparison with the paper.

## 5. Contact

Questions about responsible use, or a report of a possible data-handling problem, can be raised through this
repository's issue tracker. Do **not** include any patient data in an issue.
