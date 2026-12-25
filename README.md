# Business Entity Resolution

A pipeline that matches business records across three data sources, built for the Amazon ML Challenge 2026. For each business
in Source 1, it finds all records of the same business in Source 2 and Source 3. There may be none, one or several.

The data holds about 24 million records from India, the United States and France. Names and addresses contain abbreviations,
typos, missing parts and several scripts, and many different businesses share a name.

## Results

The challenge metric is macro F0.5 per Source 1 business, which weighs precision more heavily than recall.

| | Submitted version | Redesign |
|---|---|---|
| Validation macro F0.5 | 0.9786 | **0.9879** |
| India | 0.9665 | 0.9869 |
| United States | 0.9866 | 0.9885 |
| Precision | 0.9965 | 0.9973 |
| Recall | 0.9475 | 0.9677 |
| True pairs kept by the candidate search | 96.85% | 98.69% |
| Candidates per Source 1 business | 6.56 | 6.83 |
| Leaderboard | 0.972 | not submitted |

Validation scores come from 50,032 held-out Source 1 businesses that were not used for training or for tuning thresholds. The
redesign was completed after the competition closed and has been run on validation data only.

## Approach

1. **Normalisation.** Names and addresses are transliterated to Latin script, cleaned and split into core name, legal form,
   city, state and numbers.
2. **Candidate search.** TF-IDF searches run in both directions within each state. Further searches cover commonly confused
   states, records without an address, and names in Indian scripts (a fine-tuned multilingual bi-encoder). A small model then
   prunes the list to about seven candidates per business.
3. **Matching.** A two-stage LightGBM model scores each pair. The second stage compares a pair with the competing candidates.
4. **Re-scoring.** A fine-tuned mDeBERTa cross-encoder re-scores the pairs on which the matcher is uncertain.
5. **Selection.** A pair is accepted above a tuned threshold, and each Source 2 or Source 3 record is assigned to at most one
   business. Records without an address are decided by a separate small model.

The submitted version has the same structure, without the additional searches and the separate model for records without an
address, and with DistilBERT as the cross-encoder.

## Repository structure

```
code/business_entity_resolution/
    src/            pipeline code
    tests/          unit tests
    configs/        tuned model settings
    README.md       full instructions for both versions
jobs/               Kaggle notebooks that ran each step
docs/               data analysis and normalisation notes
utils/              output format validator
EXPERIMENTS.md      log of all experiments
SOLUTION_REPORT.md  technical report on the submitted version
```

## Getting started

Python 3.12 or later is required. The bi-encoder and cross-encoder steps also need a CUDA GPU.

```bash
git clone -b redesign https://github.com/sayanChaterjee/amazon-ml-challenge-2026.git
cd amazon-ml-challenge-2026/code/business_entity_resolution
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pip install pytest
python -m pytest tests
```

The competition data is not included in this repository. The [pipeline README](code/business_entity_resolution/README.md) lists
every step with its command or Kaggle job, inputs, hardware and runtime.

## Limitations

- The redesign has no test output or leaderboard score.
- France appears only in the unlabelled test data, so its accuracy could not be measured. In an experiment, a matcher trained
  on one country scored 0.967 (India to United States) and 0.899 (United States to India) on the other.
- Many of the remaining misses are records without an address whose name is shared by several businesses.

## Team

Team Heisenberg

- Md Kaif Sardar (team lead): [GitHub](https://github.com/MdKaifSardar/), [LinkedIn](https://www.linkedin.com/in/mdkaifsardar/)
- Sayan Chatterjee: [GitHub](https://github.com/sayanChaterjee), [LinkedIn](https://www.linkedin.com/in/sayan-chatterjee-devch/)
- Ananya Ghosh: [GitHub](https://github.com/Ananya9304), [LinkedIn](https://www.linkedin.com/in/ananya-ghosh-014b00290/)

## Licence

The code is released under the [MIT License](LICENSE). No external data or lookups are used. The pretrained models are
`intfloat/multilingual-e5-base` (MIT), `microsoft/mdeberta-v3-base` (MIT) and, in the submitted version,
`distilbert-base-multilingual-cased` (Apache 2.0).
