# Counterfeit Banknote Detection
## Reproduce the results in the coursework proposal

Extract the ZIP before running the notebook. Keep the text file beside it. In Jupyter open Banknote_Check.ipynb and choose Run All. The same calculation runs from a terminal in this folder using python verify_banknotes.py.

The calculation uses the code from Appendix B. The verified environment used NumPy 2.3.5 and scikit-learn 1.7.2. The input file stays in the original UCI order. The same four measurements always go into the same fold, so identical input rows never occur on both sides of a split.

Each output line for a model shows its name, threshold, genuine records cleared, false alarms, missed forgeries and flagged forgeries. The following scores are proportions. Multiply by 100 to express them as percentages. Compare the results to Tables 2–4. For example, the forest at 0.50 should give 754, 8, 3 and 607. Only the 0.50 threshold is used for the three-model comparison.

Data credit: Lohweg, V. (2012). Banknote Authentication. UCI Machine Learning Repository. https://doi.org/10.24432/C55P57
Source: https://archive.ics.uci.edu/dataset/267/banknote+authentication
The dataset is redistributed without modification under Creative Commons Attribution 4.0 International. https://creativecommons.org/licenses/by/4.0/

These files support the experimental results presented in the coursework proposal.
