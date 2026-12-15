# CinC 2027 abstract, draft 1 (2026-12-15)

Not submitted. Text in [brackets] waits for a result.

**Title:** Describing Children's Heart Murmurs with Simple Models: A Repeated, Pre-Declared Evaluation on Public Data

**Aim:** Most heart-sound models only say whether a murmur is present. I tested how well a small model can describe a systolic murmur's timing, shape, pitch and quality from four chest positions.

**Methods:** I used 598 four-position records from 568 children in the public CirCor DigiScope dataset. Each recording was cut into 26 phases of the heartbeat and 8 frequency bands. The first model chose among 17 linear setups. The second, a small multi-task network, also learned from 344 records with missing positions, skipping absent labels. The final model averaged their probabilities. Testing used nested five-fold cross-validation grouped by child, repeated on five different splits. The comparison and its success rule were written down before any result: the 95% bootstrap interval for the gain had to stay above zero on every split. The score was recall averaged over classes, then over the four tasks (chance 0.27).

**Results:** The linear model averaged 0.637 and the combined model 0.691. The gain was 0.042 to 0.070, with the interval above zero on all five splits. A sixth split, created after the model was fixed, confirmed it (0.063, 95% CI 0.036 to 0.092). The largest gains were in shape (0.598 to 0.680) and timing (0.603 to 0.678). About 16% of murmurs were still called normal, and recall for blowing murmurs was only 0.39. It was the only one of 14 changes tested in that round to pass. A small CNN alone did worse than the linear model, and pretraining it on about 6,700 outside recordings did not help.

**Conclusion:** With about 120 murmur cases, using incomplete records and several labels together helped more than adding outside recordings. All splits reuse the same children and the dataset's own heartbeat marks, so the model still needs testing on new patients.
