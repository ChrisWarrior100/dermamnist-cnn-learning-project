# DermaMNIST CNN learning project

## What this project does

This is a small learning exercise that trains a convolutional neural network (CNN) to sort tiny skin-lesion pictures into seven dataset categories. A CNN learns visual patterns from examples. It does not understand a diagnosis, and these results are not suitable for care or screening.

The images are 28 by 28 pixels. The project uses the standard MedMNIST training, validation, and test partitions. The validation partition chooses the best training epoch by macro AUC. The test partition is used for the reported comparisons.

## What is in the dataset

DermaMNIST has 10,015 images. Class numbers and counts in each partition:

| ID | Dataset category | Train | Validation | Test |
|---:|---|---:|---:|---:|
| 0 | Actinic keratoses and intraepithelial carcinoma | 228 | 33 | 66 |
| 1 | Basal cell carcinoma | 359 | 52 | 103 |
| 2 | Benign keratosis-like lesions | 769 | 110 | 220 |
| 3 | Dermatofibroma | 80 | 12 | 23 |
| 4 | Melanoma | 779 | 111 | 223 |
| 5 | Melanocytic nevi | 4,693 | 671 | 1,341 |
| 6 | Vascular lesions | 99 | 14 | 29 |
| **Total** |  | **7,007** | **1,003** | **2,005** |

The dataset is very imbalanced: about two thirds of the test images are melanocytic nevi. `class_examples.png` shows one training image from each category.

## Baseline and CNN results

The simple baseline always predicts the most common training category, melanocytic nevi. It gets 0.669 test accuracy because that category makes up 1,341 of 2,005 test images. It finds none of the test melanomas (melanoma recall 0.000).

The first CNN did not use class weights. Validation selected epoch 19 (validation macro AUC 0.936). On the test split it reached 0.775 accuracy and 0.931 macro AUC. Its melanoma precision was 0.585 and melanoma recall was 0.323 (72 of 223 melanoma images found). It predicted melanocytic nevi for 118 of the 223 melanomas.

A second run used class weights so errors on less common training categories count more during learning. Validation selected epoch 30 (validation macro AUC 0.927). Its test accuracy was 0.706 and macro AUC was 0.926. Melanoma precision was 0.382 and recall was 0.605 (135 of 223 melanoma images found).

| Measure | Always predict nevi | CNN, no weights | CNN, class weights |
|---|---:|---:|---:|
| Test accuracy | 0.669 | 0.775 | 0.706 |
| Test macro AUC | — | 0.931 | 0.926 |
| Melanoma precision | 0.000 | 0.585 | 0.382 |
| Melanoma recall | 0.000 | 0.323 | 0.605 |
| Macro recall | 0.143 | 0.537 | 0.609 |

Class weights made the network find more melanomas in this test split, while it also made more false melanoma predictions and reduced overall accuracy. These scores describe this dataset and these particular runs; they do not establish how the model would perform in a clinic.

## Key observations

- Accuracy hides weak performance on smaller classes. Melanocytic nevi make up about 67% of the test set, so the always-nevi baseline reaches 0.669 accuracy while finding none of the melanomas.
- Class weights raised melanoma recall from 0.323 to 0.605, while melanoma precision fell from 0.585 to 0.382 and overall accuracy fell from 0.775 to 0.706.
- Macro AUC changed little: 0.931 without class weights and 0.926 with class weights.
- Rare-class test results are uncertain because the test groups are small; dermatofibroma, for example, has only 23 images.
- Same-lesion overlap across the standard partitions limits how much these scores can say about performance on previously unseen lesions.

## Possible next steps

- Evaluate on the leakage-free DermaMNIST-C split.
- Repeat each experiment with several random seeds and summarize the variation.
- Try data augmentation and compare the standard image size with larger resized inputs, keeping in mind that upscaling does not restore lost detail.
- Choose settings using training and validation data, then evaluate once on a separate test set after the choices are fixed.
## Important evaluation notes

- The same test partition has been used for both CNN experiments. Treat the weighted run as an exploratory comparison, not as a fresh independent final test. Repeatedly trying changes and comparing their test scores can make results look better than they will be on new data.
- These runs use one fixed random seed each; they do not show how results vary across independent training runs.
- Some categories are small. For example, the dermatofibroma test category has only 23 images, so a few predictions can shift its reported recall noticeably.
- A 2025 analysis found that 1,006 of 7,470 lesions (about 13.5%) appear in more than one DermaMNIST partition. This includes 886 overlapping train-test images from 641 lesions. The overlap can make scores too optimistic for genuinely new lesions, so the standard split is not a strict lesion-independent test. The study reported 0.735 accuracy for ResNet-18 on original 28-by-28 DermaMNIST and 0.676 (standard deviation 0.009) on DermaMNIST-E; those results use different experiments and are not directly comparable to this CNN.
- The 28-by-28 images discard much of the detail present in the original photographs. The source dataset also does not represent every camera, setting, or patient population.

## What not to conclude

Do not use this CNN to diagnose, rule out, prioritize, or screen a skin lesion. Do not interpret its predictions as medical advice. A high AUC does not mean the model is safe: the first CNN missed many melanomas at its default highest-probability decision rule, and class weighting traded some accuracy and precision for higher melanoma recall. This is a coding and machine-learning exercise only.

## How this was made

I'm a pre-med student with no prior Python experience. I used ChatGPT's Codex agent to help set up the Python environment, review the provided training code, explain the results, and run the class-weights experiment. I chose the project and reviewed the outputs, and I'm still learning how the code works line by line.

## Re-run the project

The scripts, logs, and plots are included in this upload. The training scripts need a configured Python environment and the DermaMNIST data to run. The first-run outputs are preserved as `run1_results.txt`, `run1_confusion_matrix.png`, and `run1_wrong_examples.png`; the current run outputs are `results.txt`, `confusion_matrix.png`, and `wrong_examples.png`. The class-weighted script is a separate copy of the original script, with `USE_CLASS_WEIGHTS = True` and the baseline comparison deferred until final test evaluation.

## References

- [MedMNIST project and dataset documentation](https://medmnist.com/)
- [MedMNIST v2 paper](https://doi.org/10.1038/s41597-022-01721-8)
- [Analysis of DermaMNIST data quality and split overlap](https://pmc.ncbi.nlm.nih.gov/articles/PMC11787307/)
