# Heart murmur

A model that listens to a child's heart at the four standard chest spots (aortic, pulmonary, tricuspid, mitral) and writes a cardiologist-style murmur report. The report covers whether a murmur is present, where it is loudest, how loud it is (grade), when it happens (timing), and its shape, pitch and quality.

## Data

The project uses the [CirCor DigiScope Phonocardiogram Dataset v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/) on PhysioNet. It is open access, about 470 MB zipped, and licensed ODC-By 1.0. It contains about 5,000 recordings from 942 children in Brazil, with expert murmur labels.

## Baseline to compare against

Nogueira et al., "Towards Automatic Heart Murmur Characterization from Multi-spot Phonocardiograms" ([arXiv 2611.03654](https://arxiv.org/html/2611.03654)). The paper uses the 735 patients that have all four chest spots recorded, with patient-level 5-fold stratified cross-validation. Scores are UMS (unweighted mean recall):

| Attribute | Late fusion (per-spot XGBoost or RF) | Multi-input CNN |
|---|---|---|
| Grading | 93.8 | 78.2 |
| Timing | 86.5 | 78.3 |
| Shape | 86.5 | 73.9 |
| Pitch | 85.6 | 76.1 |
| Quality | 87.0 | 80.0 |

The paper reports its single multi-output CNN only as a range, 72.6 to 79.4 UMS across the five attributes.

## Folder layout

```
data/raw/        CirCor download (git-ignored)
src/             code
results/         tables and figures
notebooks/       exploration
```

## Setup (PowerShell)

```powershell
cd "D:\Connor's_Drive\heart-murmur"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src\download_data.py
python src\check_data.py
```

## ISEF notes

- Write the research plan, abstract and poster in your own words. ISEF does not allow generative AI for those.
- Get Forms 1, 1A and 1B approved before running experiments.
- Log any AI help with code for the AI disclosure.
