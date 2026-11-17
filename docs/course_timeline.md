# Final Project Topic and Timeline

## Project Topic
**Characterizing heart murmurs from heart-sound recordings taken at multiple spots on the chest.**

Doctors listen to a child's heart at four standard spots on the chest. When they hear a murmur, they describe it: when it happens in the heartbeat, its shape, how loud it is, its pitch and its quality. My project builds one machine learning model that takes the recordings from all four spots together and predicts:
- whether a murmur is present
- which spot it is loudest at
- its timing, shape, loudness grade, pitch and quality

I will compare my model against a published method that trains a separate model for each spot and combines their answers. My goal is to see whether one shared model can match or beat that approach.

**Data:** the CirCor DigiScope dataset, a public collection of children's heart recordings. The public portion has 942 patients and 3,163 recordings. My main group is the 598 patients who were recorded at all four spots, 120 of whom have a murmur.

## Timeline

- **Nov 10 – Nov 17: Research and data collection** *(done)*
  - Read the main paper this project builds on, plus related work.
  - Downloaded the dataset and checked that every file is complete and correct.
  - Organized the patient and recording information, counted the patients in each category, and noted the data's limits (some categories have very few patients).

- **Nov 17 – Nov 18: Data preparation and testing the code** *(in progress)*
  - Split the patients into five groups for training and testing, so no patient is ever in both.
  - Tested the full pipeline on simulated heart sounds to make sure it works before using the real data.

- **Nov 19 – Nov 21: Feature extraction and baseline**
  - Turned each recording into numbers the models can learn from: sound-frequency features, plus features from a pretrained audio model.
  - Rebuilt the published method and measured how well it does on my data.

- **Nov 22 – Nov 25: Building and training my model**
  - Train the combined four-spot model.
  - Compare it to the baseline on the same patients, with an accuracy measure that treats rare categories fairly.

- **Nov 26 – Nov 28: Extra experiments and analysis** *(Thanksgiving, lighter week)*
  - Test which parts of the model matter, for example how it weighs the four spots.
  - Try data augmentation (adding small amounts of noise to the training recordings) to help with the rare categories.
  - Look at where the model makes mistakes.

- **Nov 29 – Dec 1: Report and presentation**
  - Make charts and tables of the results, and write the report or presentation.

- **Dec 2: Final check**
  - Re-check every number against the saved results and finish edits.

- **Dec 3: Submit the final project**
