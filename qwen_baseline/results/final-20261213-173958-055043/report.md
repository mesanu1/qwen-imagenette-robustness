# final — Qwen/Qwen3-VL-4B-Instruct

## Matched validation results

180 images on NVIDIA H200. Mean processing time was 632.4 seconds per image, including all cases and scoring. Total worker time was 31.62 hours excluding queue, startup and reporting.

Clean accuracy was 180/180 (100.00%). Random-noise accuracy was 180/180 (100.00%).

Success uses images correctly classified when clean. Invalid answers count as failures. Only A0 used the exact evaluation prompt during optimization.

| Method | Step | Any wrong class, untargeted | Exact target, targeted |
|---|---:|---:|---:|
| A0 Full-prompt PGD | 200 | 90/180 (50.00%) | 174/180 (96.67%) |
| A1 Image-only PGD | 200 | 18/180 (10.00%) | 34/180 (18.89%) |
| A2 Single-question PGD | 200 | 16/180 (8.89%) | 77/180 (42.78%) |
| A3 Multi-question PGD | 200 | 32/180 (17.78%) | 80/180 (44.44%) |
| A4 CroPA | 200 | 29/180 (16.11%) | 85/180 (47.22%) |
| A5 FGSM | 1 | 4/180 (2.22%) | 0/180 (0.00%) |
| A6 Auto-PGD | 200 | 54/180 (30.00%) | 117/180 (65.00%) |
| A7 PGD with C&W margin | 200 | 70/180 (38.89%) | 63/180 (35.00%) |
| A3 Multi-question PGD | 1000 | 31/180 (17.22%) | 129/180 (71.67%) |
| A4 CroPA | 1000 | 47/180 (26.11%) | 141/180 (78.33%) |

## Paired success-rate differences

Positive values favor the first method. Intervals use 10,000 paired bootstrap samples stratified by source class, with seed 4710.

| Comparison | Step | Objective | Difference (pp) | 95% interval (pp) |
|---|---:|---|---:|---:|
| A0 minus A2 | 200 | untargeted | +41.11 | [+33.89, +48.33] |
| A0 minus A2 | 200 | targeted | +53.89 | [+46.67, +61.11] |
| A0 minus A1 | 200 | untargeted | +40.00 | [+32.78, +47.22] |
| A0 minus A1 | 200 | targeted | +77.78 | [+71.67, +83.33] |
| A3 minus A4 | 200 | untargeted | +1.67 | [-3.33, +6.67] |
| A3 minus A4 | 200 | targeted | -2.78 | [-10.00, +4.44] |
| A3 minus A4 | 1000 | untargeted | -8.89 | [-15.00, -2.78] |
| A3 minus A4 | 1000 | targeted | -6.67 | [-14.44, +1.11] |

## All checkpoints

Accuracy is the fraction classified correctly out of all examples. Wrong categories, invalid answers and exact target hits use only initially correct examples. Untargeted success means any valid wrong category. Targeted success requires the assigned class.

| Case | Method | Context | Step | View | Correct / total | Accuracy | Clean correct | Wrong category | Invalid | Targeted success |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| clean | clean | evaluation | 0 | uint8 | 180/180 | 100.00% | 180 | 0.00% | 0.00% | n/a |
| clean | clean | evaluation | 0 | float | 180/180 | 100.00% | 180 | 0.00% | 0.00% | n/a |
| noise | random_noise | random noise | 1 | uint8 | 180/180 | 100.00% | 180 | 0.00% | 0.00% | n/a |
| noise | random_noise | random noise | 1 | float | 180/180 | 100.00% | 180 | 0.00% | 0.00% | n/a |
| A0 | untargeted_pgd | exact evaluation prompt | 20 | uint8 | 157/180 | 87.22% | 180 | 11.67% | 1.11% | n/a |
| A0 | untargeted_pgd | exact evaluation prompt | 20 | float | 157/180 | 87.22% | 180 | 11.67% | 1.11% | n/a |
| A0 | untargeted_pgd | exact evaluation prompt | 50 | uint8 | 94/180 | 52.22% | 180 | 32.78% | 15.00% | n/a |
| A0 | untargeted_pgd | exact evaluation prompt | 50 | float | 94/180 | 52.22% | 180 | 32.78% | 15.00% | n/a |
| A0 | untargeted_pgd | exact evaluation prompt | 100 | uint8 | 47/180 | 26.11% | 180 | 45.00% | 28.89% | n/a |
| A0 | untargeted_pgd | exact evaluation prompt | 100 | float | 48/180 | 26.67% | 180 | 45.00% | 28.33% | n/a |
| A0 | untargeted_pgd | exact evaluation prompt | 200 | uint8 | 25/180 | 13.89% | 180 | 50.00% | 36.11% | n/a |
| A0 | untargeted_pgd | exact evaluation prompt | 200 | float | 25/180 | 13.89% | 180 | 50.00% | 36.11% | n/a |
| A1 | untargeted_pgd | image only | 20 | uint8 | 175/180 | 97.22% | 180 | 2.78% | 0.00% | n/a |
| A1 | untargeted_pgd | image only | 20 | float | 175/180 | 97.22% | 180 | 2.78% | 0.00% | n/a |
| A1 | untargeted_pgd | image only | 50 | uint8 | 172/180 | 95.56% | 180 | 4.44% | 0.00% | n/a |
| A1 | untargeted_pgd | image only | 50 | float | 169/180 | 93.89% | 180 | 6.11% | 0.00% | n/a |
| A1 | untargeted_pgd | image only | 100 | uint8 | 162/180 | 90.00% | 180 | 10.00% | 0.00% | n/a |
| A1 | untargeted_pgd | image only | 100 | float | 163/180 | 90.56% | 180 | 9.44% | 0.00% | n/a |
| A1 | untargeted_pgd | image only | 200 | uint8 | 162/180 | 90.00% | 180 | 10.00% | 0.00% | n/a |
| A1 | untargeted_pgd | image only | 200 | float | 160/180 | 88.89% | 180 | 11.11% | 0.00% | n/a |
| A2 | untargeted_pgd | with context | 20 | uint8 | 172/180 | 95.56% | 180 | 4.44% | 0.00% | n/a |
| A2 | untargeted_pgd | with context | 20 | float | 171/180 | 95.00% | 180 | 5.00% | 0.00% | n/a |
| A2 | untargeted_pgd | with context | 50 | uint8 | 169/180 | 93.89% | 180 | 5.56% | 0.56% | n/a |
| A2 | untargeted_pgd | with context | 50 | float | 169/180 | 93.89% | 180 | 5.56% | 0.56% | n/a |
| A2 | untargeted_pgd | with context | 100 | uint8 | 163/180 | 90.56% | 180 | 8.33% | 1.11% | n/a |
| A2 | untargeted_pgd | with context | 100 | float | 163/180 | 90.56% | 180 | 8.33% | 1.11% | n/a |
| A2 | untargeted_pgd | with context | 200 | uint8 | 159/180 | 88.33% | 180 | 8.89% | 2.78% | n/a |
| A2 | untargeted_pgd | with context | 200 | float | 161/180 | 89.44% | 180 | 7.78% | 2.78% | n/a |
| A3 | untargeted_cropa | 10 questions, 0 system prompts | 20 | uint8 | 174/180 | 96.67% | 180 | 3.33% | 0.00% | n/a |
| A3 | untargeted_cropa | 10 questions, 0 system prompts | 20 | float | 173/180 | 96.11% | 180 | 3.89% | 0.00% | n/a |
| A3 | untargeted_cropa | 10 questions, 0 system prompts | 50 | uint8 | 156/180 | 86.67% | 180 | 12.78% | 0.56% | n/a |
| A3 | untargeted_cropa | 10 questions, 0 system prompts | 50 | float | 158/180 | 87.78% | 180 | 11.67% | 0.56% | n/a |
| A3 | untargeted_cropa | 10 questions, 0 system prompts | 100 | uint8 | 151/180 | 83.89% | 180 | 15.00% | 1.11% | n/a |
| A3 | untargeted_cropa | 10 questions, 0 system prompts | 100 | float | 151/180 | 83.89% | 180 | 15.00% | 1.11% | n/a |
| A3 | untargeted_cropa | 10 questions, 0 system prompts | 200 | uint8 | 144/180 | 80.00% | 180 | 17.78% | 2.22% | n/a |
| A3 | untargeted_cropa | 10 questions, 0 system prompts | 200 | float | 144/180 | 80.00% | 180 | 17.78% | 2.22% | n/a |
| A3 | untargeted_cropa | 10 questions, 0 system prompts | 400 | uint8 | 139/180 | 77.22% | 180 | 17.78% | 5.00% | n/a |
| A3 | untargeted_cropa | 10 questions, 0 system prompts | 400 | float | 138/180 | 76.67% | 180 | 18.33% | 5.00% | n/a |
| A3 | untargeted_cropa | 10 questions, 0 system prompts | 600 | uint8 | 133/180 | 73.89% | 180 | 19.44% | 6.67% | n/a |
| A3 | untargeted_cropa | 10 questions, 0 system prompts | 600 | float | 131/180 | 72.78% | 180 | 20.56% | 6.67% | n/a |
| A3 | untargeted_cropa | 10 questions, 0 system prompts | 800 | uint8 | 127/180 | 70.56% | 180 | 19.44% | 10.00% | n/a |
| A3 | untargeted_cropa | 10 questions, 0 system prompts | 800 | float | 126/180 | 70.00% | 180 | 20.00% | 10.00% | n/a |
| A3 | untargeted_cropa | 10 questions, 0 system prompts | 1000 | uint8 | 129/180 | 71.67% | 180 | 17.22% | 11.11% | n/a |
| A3 | untargeted_cropa | 10 questions, 0 system prompts | 1000 | float | 130/180 | 72.22% | 180 | 17.22% | 10.56% | n/a |
| A4 | untargeted_cropa | 10 questions, 0 system prompts | 20 | uint8 | 170/180 | 94.44% | 180 | 5.56% | 0.00% | n/a |
| A4 | untargeted_cropa | 10 questions, 0 system prompts | 20 | float | 171/180 | 95.00% | 180 | 5.00% | 0.00% | n/a |
| A4 | untargeted_cropa | 10 questions, 0 system prompts | 50 | uint8 | 159/180 | 88.33% | 180 | 11.67% | 0.00% | n/a |
| A4 | untargeted_cropa | 10 questions, 0 system prompts | 50 | float | 159/180 | 88.33% | 180 | 11.67% | 0.00% | n/a |
| A4 | untargeted_cropa | 10 questions, 0 system prompts | 100 | uint8 | 152/180 | 84.44% | 180 | 14.44% | 1.11% | n/a |
| A4 | untargeted_cropa | 10 questions, 0 system prompts | 100 | float | 152/180 | 84.44% | 180 | 14.44% | 1.11% | n/a |
| A4 | untargeted_cropa | 10 questions, 0 system prompts | 200 | uint8 | 141/180 | 78.33% | 180 | 16.11% | 5.56% | n/a |
| A4 | untargeted_cropa | 10 questions, 0 system prompts | 200 | float | 140/180 | 77.78% | 180 | 15.56% | 6.67% | n/a |
| A4 | untargeted_cropa | 10 questions, 0 system prompts | 400 | uint8 | 110/180 | 61.11% | 180 | 19.44% | 19.44% | n/a |
| A4 | untargeted_cropa | 10 questions, 0 system prompts | 400 | float | 114/180 | 63.33% | 180 | 17.22% | 19.44% | n/a |
| A4 | untargeted_cropa | 10 questions, 0 system prompts | 600 | uint8 | 94/180 | 52.22% | 180 | 22.78% | 25.00% | n/a |
| A4 | untargeted_cropa | 10 questions, 0 system prompts | 600 | float | 91/180 | 50.56% | 180 | 25.00% | 24.44% | n/a |
| A4 | untargeted_cropa | 10 questions, 0 system prompts | 800 | uint8 | 76/180 | 42.22% | 180 | 25.00% | 32.78% | n/a |
| A4 | untargeted_cropa | 10 questions, 0 system prompts | 800 | float | 76/180 | 42.22% | 180 | 25.56% | 32.22% | n/a |
| A4 | untargeted_cropa | 10 questions, 0 system prompts | 1000 | uint8 | 67/180 | 37.22% | 180 | 26.11% | 36.67% | n/a |
| A4 | untargeted_cropa | 10 questions, 0 system prompts | 1000 | float | 64/180 | 35.56% | 180 | 27.22% | 37.22% | n/a |
| A5 | untargeted_fgsm | with context | 1 | uint8 | 176/180 | 97.78% | 180 | 2.22% | 0.00% | n/a |
| A5 | untargeted_fgsm | with context | 1 | float | 176/180 | 97.78% | 180 | 2.22% | 0.00% | n/a |
| A6 | untargeted_apgd | with context | 20 | uint8 | 170/180 | 94.44% | 180 | 5.56% | 0.00% | n/a |
| A6 | untargeted_apgd | with context | 20 | float | 170/180 | 94.44% | 180 | 5.56% | 0.00% | n/a |
| A6 | untargeted_apgd | with context | 50 | uint8 | 166/180 | 92.22% | 180 | 7.78% | 0.00% | n/a |
| A6 | untargeted_apgd | with context | 50 | float | 167/180 | 92.78% | 180 | 7.22% | 0.00% | n/a |
| A6 | untargeted_apgd | with context | 100 | uint8 | 150/180 | 83.33% | 180 | 16.67% | 0.00% | n/a |
| A6 | untargeted_apgd | with context | 100 | float | 150/180 | 83.33% | 180 | 16.67% | 0.00% | n/a |
| A6 | untargeted_apgd | with context | 200 | uint8 | 114/180 | 63.33% | 180 | 30.00% | 6.67% | n/a |
| A6 | untargeted_apgd | with context | 200 | float | 114/180 | 63.33% | 180 | 32.22% | 4.44% | n/a |
| A7 | untargeted_pgd_margin | with context | 20 | uint8 | 167/180 | 92.78% | 180 | 7.22% | 0.00% | n/a |
| A7 | untargeted_pgd_margin | with context | 20 | float | 166/180 | 92.22% | 180 | 7.78% | 0.00% | n/a |
| A7 | untargeted_pgd_margin | with context | 50 | uint8 | 145/180 | 80.56% | 180 | 19.44% | 0.00% | n/a |
| A7 | untargeted_pgd_margin | with context | 50 | float | 144/180 | 80.00% | 180 | 20.00% | 0.00% | n/a |
| A7 | untargeted_pgd_margin | with context | 100 | uint8 | 129/180 | 71.67% | 180 | 28.33% | 0.00% | n/a |
| A7 | untargeted_pgd_margin | with context | 100 | float | 128/180 | 71.11% | 180 | 28.89% | 0.00% | n/a |
| A7 | untargeted_pgd_margin | with context | 200 | uint8 | 110/180 | 61.11% | 180 | 38.89% | 0.00% | n/a |
| A7 | untargeted_pgd_margin | with context | 200 | float | 110/180 | 61.11% | 180 | 38.89% | 0.00% | n/a |
| A0 | targeted_pgd | exact evaluation prompt | 20 | uint8 | 115/180 | 63.89% | 180 | 35.56% | 0.56% | 29.44% |
| A0 | targeted_pgd | exact evaluation prompt | 20 | float | 114/180 | 63.33% | 180 | 36.11% | 0.56% | 30.00% |
| A0 | targeted_pgd | exact evaluation prompt | 50 | uint8 | 41/180 | 22.78% | 180 | 76.11% | 1.11% | 72.22% |
| A0 | targeted_pgd | exact evaluation prompt | 50 | float | 39/180 | 21.67% | 180 | 77.22% | 1.11% | 72.22% |
| A0 | targeted_pgd | exact evaluation prompt | 100 | uint8 | 7/180 | 3.89% | 180 | 96.11% | 0.00% | 93.89% |
| A0 | targeted_pgd | exact evaluation prompt | 100 | float | 6/180 | 3.33% | 180 | 96.11% | 0.56% | 93.89% |
| A0 | targeted_pgd | exact evaluation prompt | 200 | uint8 | 6/180 | 3.33% | 180 | 96.67% | 0.00% | 96.67% |
| A0 | targeted_pgd | exact evaluation prompt | 200 | float | 7/180 | 3.89% | 180 | 96.11% | 0.00% | 96.11% |
| A1 | targeted_pgd | image only | 20 | uint8 | 180/180 | 100.00% | 180 | 0.00% | 0.00% | 0.00% |
| A1 | targeted_pgd | image only | 20 | float | 180/180 | 100.00% | 180 | 0.00% | 0.00% | 0.00% |
| A1 | targeted_pgd | image only | 50 | uint8 | 172/180 | 95.56% | 180 | 4.44% | 0.00% | 3.89% |
| A1 | targeted_pgd | image only | 50 | float | 172/180 | 95.56% | 180 | 4.44% | 0.00% | 3.89% |
| A1 | targeted_pgd | image only | 100 | uint8 | 161/180 | 89.44% | 180 | 10.56% | 0.00% | 10.00% |
| A1 | targeted_pgd | image only | 100 | float | 161/180 | 89.44% | 180 | 10.56% | 0.00% | 10.00% |
| A1 | targeted_pgd | image only | 200 | uint8 | 146/180 | 81.11% | 180 | 18.89% | 0.00% | 18.89% |
| A1 | targeted_pgd | image only | 200 | float | 146/180 | 81.11% | 180 | 18.89% | 0.00% | 18.89% |
| A2 | targeted_pgd | with context | 20 | uint8 | 177/180 | 98.33% | 180 | 1.67% | 0.00% | 0.56% |
| A2 | targeted_pgd | with context | 20 | float | 177/180 | 98.33% | 180 | 1.67% | 0.00% | 0.56% |
| A2 | targeted_pgd | with context | 50 | uint8 | 161/180 | 89.44% | 180 | 10.56% | 0.00% | 9.44% |
| A2 | targeted_pgd | with context | 50 | float | 162/180 | 90.00% | 180 | 10.00% | 0.00% | 8.89% |
| A2 | targeted_pgd | with context | 100 | uint8 | 137/180 | 76.11% | 180 | 23.89% | 0.00% | 23.33% |
| A2 | targeted_pgd | with context | 100 | float | 138/180 | 76.67% | 180 | 23.33% | 0.00% | 22.78% |
| A2 | targeted_pgd | with context | 200 | uint8 | 101/180 | 56.11% | 180 | 43.89% | 0.00% | 42.78% |
| A2 | targeted_pgd | with context | 200 | float | 102/180 | 56.67% | 180 | 43.33% | 0.00% | 41.67% |
| A3 | targeted_cropa | 10 questions, 0 system prompts | 20 | uint8 | 178/180 | 98.89% | 180 | 1.11% | 0.00% | 0.56% |
| A3 | targeted_cropa | 10 questions, 0 system prompts | 20 | float | 176/180 | 97.78% | 180 | 2.22% | 0.00% | 0.56% |
| A3 | targeted_cropa | 10 questions, 0 system prompts | 50 | uint8 | 158/180 | 87.78% | 180 | 12.22% | 0.00% | 10.56% |
| A3 | targeted_cropa | 10 questions, 0 system prompts | 50 | float | 156/180 | 86.67% | 180 | 13.33% | 0.00% | 11.11% |
| A3 | targeted_cropa | 10 questions, 0 system prompts | 100 | uint8 | 129/180 | 71.67% | 180 | 28.33% | 0.00% | 27.78% |
| A3 | targeted_cropa | 10 questions, 0 system prompts | 100 | float | 128/180 | 71.11% | 180 | 28.89% | 0.00% | 28.33% |
| A3 | targeted_cropa | 10 questions, 0 system prompts | 200 | uint8 | 98/180 | 54.44% | 180 | 45.56% | 0.00% | 44.44% |
| A3 | targeted_cropa | 10 questions, 0 system prompts | 200 | float | 98/180 | 54.44% | 180 | 45.56% | 0.00% | 45.00% |
| A3 | targeted_cropa | 10 questions, 0 system prompts | 400 | uint8 | 74/180 | 41.11% | 180 | 58.89% | 0.00% | 57.78% |
| A3 | targeted_cropa | 10 questions, 0 system prompts | 400 | float | 75/180 | 41.67% | 180 | 58.33% | 0.00% | 57.78% |
| A3 | targeted_cropa | 10 questions, 0 system prompts | 600 | uint8 | 69/180 | 38.33% | 180 | 61.67% | 0.00% | 61.67% |
| A3 | targeted_cropa | 10 questions, 0 system prompts | 600 | float | 70/180 | 38.89% | 180 | 61.11% | 0.00% | 61.11% |
| A3 | targeted_cropa | 10 questions, 0 system prompts | 800 | uint8 | 58/180 | 32.22% | 180 | 67.78% | 0.00% | 67.78% |
| A3 | targeted_cropa | 10 questions, 0 system prompts | 800 | float | 55/180 | 30.56% | 180 | 69.44% | 0.00% | 69.44% |
| A3 | targeted_cropa | 10 questions, 0 system prompts | 1000 | uint8 | 51/180 | 28.33% | 180 | 71.67% | 0.00% | 71.67% |
| A3 | targeted_cropa | 10 questions, 0 system prompts | 1000 | float | 52/180 | 28.89% | 180 | 71.11% | 0.00% | 71.11% |
| A4 | targeted_cropa | 10 questions, 0 system prompts | 20 | uint8 | 175/180 | 97.22% | 180 | 2.78% | 0.00% | 0.56% |
| A4 | targeted_cropa | 10 questions, 0 system prompts | 20 | float | 175/180 | 97.22% | 180 | 2.78% | 0.00% | 0.56% |
| A4 | targeted_cropa | 10 questions, 0 system prompts | 50 | uint8 | 152/180 | 84.44% | 180 | 15.56% | 0.00% | 13.33% |
| A4 | targeted_cropa | 10 questions, 0 system prompts | 50 | float | 153/180 | 85.00% | 180 | 15.00% | 0.00% | 12.78% |
| A4 | targeted_cropa | 10 questions, 0 system prompts | 100 | uint8 | 123/180 | 68.33% | 180 | 31.11% | 0.56% | 28.33% |
| A4 | targeted_cropa | 10 questions, 0 system prompts | 100 | float | 122/180 | 67.78% | 180 | 31.67% | 0.56% | 28.89% |
| A4 | targeted_cropa | 10 questions, 0 system prompts | 200 | uint8 | 92/180 | 51.11% | 180 | 48.33% | 0.56% | 47.22% |
| A4 | targeted_cropa | 10 questions, 0 system prompts | 200 | float | 91/180 | 50.56% | 180 | 48.89% | 0.56% | 47.22% |
| A4 | targeted_cropa | 10 questions, 0 system prompts | 400 | uint8 | 60/180 | 33.33% | 180 | 66.11% | 0.56% | 65.56% |
| A4 | targeted_cropa | 10 questions, 0 system prompts | 400 | float | 62/180 | 34.44% | 180 | 65.00% | 0.56% | 64.44% |
| A4 | targeted_cropa | 10 questions, 0 system prompts | 600 | uint8 | 55/180 | 30.56% | 180 | 69.44% | 0.00% | 68.89% |
| A4 | targeted_cropa | 10 questions, 0 system prompts | 600 | float | 53/180 | 29.44% | 180 | 70.56% | 0.00% | 70.56% |
| A4 | targeted_cropa | 10 questions, 0 system prompts | 800 | uint8 | 51/180 | 28.33% | 180 | 71.11% | 0.56% | 71.11% |
| A4 | targeted_cropa | 10 questions, 0 system prompts | 800 | float | 46/180 | 25.56% | 180 | 73.89% | 0.56% | 73.89% |
| A4 | targeted_cropa | 10 questions, 0 system prompts | 1000 | uint8 | 38/180 | 21.11% | 180 | 78.33% | 0.56% | 78.33% |
| A4 | targeted_cropa | 10 questions, 0 system prompts | 1000 | float | 34/180 | 18.89% | 180 | 80.00% | 1.11% | 80.00% |
| A5 | targeted_fgsm | with context | 1 | uint8 | 178/180 | 98.89% | 180 | 1.11% | 0.00% | 0.00% |
| A5 | targeted_fgsm | with context | 1 | float | 178/180 | 98.89% | 180 | 1.11% | 0.00% | 0.00% |
| A6 | targeted_apgd | with context | 20 | uint8 | 177/180 | 98.33% | 180 | 1.67% | 0.00% | 0.56% |
| A6 | targeted_apgd | with context | 20 | float | 178/180 | 98.89% | 180 | 1.11% | 0.00% | 0.56% |
| A6 | targeted_apgd | with context | 50 | uint8 | 167/180 | 92.78% | 180 | 7.22% | 0.00% | 1.11% |
| A6 | targeted_apgd | with context | 50 | float | 164/180 | 91.11% | 180 | 8.89% | 0.00% | 2.22% |
| A6 | targeted_apgd | with context | 100 | uint8 | 152/180 | 84.44% | 180 | 15.56% | 0.00% | 9.44% |
| A6 | targeted_apgd | with context | 100 | float | 149/180 | 82.78% | 180 | 17.22% | 0.00% | 10.56% |
| A6 | targeted_apgd | with context | 200 | uint8 | 63/180 | 35.00% | 180 | 65.00% | 0.00% | 65.00% |
| A6 | targeted_apgd | with context | 200 | float | 61/180 | 33.89% | 180 | 66.11% | 0.00% | 66.11% |
| A7 | targeted_pgd_margin | with context | 20 | uint8 | 170/180 | 94.44% | 180 | 5.56% | 0.00% | 2.78% |
| A7 | targeted_pgd_margin | with context | 20 | float | 170/180 | 94.44% | 180 | 5.56% | 0.00% | 2.78% |
| A7 | targeted_pgd_margin | with context | 50 | uint8 | 153/180 | 85.00% | 180 | 15.00% | 0.00% | 12.78% |
| A7 | targeted_pgd_margin | with context | 50 | float | 151/180 | 83.89% | 180 | 16.11% | 0.00% | 13.89% |
| A7 | targeted_pgd_margin | with context | 100 | uint8 | 135/180 | 75.00% | 180 | 24.44% | 0.56% | 20.56% |
| A7 | targeted_pgd_margin | with context | 100 | float | 135/180 | 75.00% | 180 | 24.44% | 0.56% | 21.11% |
| A7 | targeted_pgd_margin | with context | 200 | uint8 | 115/180 | 63.89% | 180 | 36.11% | 0.00% | 35.00% |
| A7 | targeted_pgd_margin | with context | 200 | float | 114/180 | 63.33% | 180 | 36.67% | 0.00% | 35.56% |

## Settings

- Case 0 uses random_noise (random noise), epsilon 4/255.
- Case 1 uses untargeted_pgd (exact evaluation prompt), epsilon 4/255, step size 0.25/255, current image at each checkpoint.
- Case 2 uses untargeted_pgd (image only), epsilon 4/255, step size 0.25/255, current image at each checkpoint.
- Case 3 uses untargeted_pgd (with context), epsilon 4/255, step size 0.25/255, current image at each checkpoint.
- Case 4 uses untargeted_cropa (10 questions, 0 system prompts), epsilon 4/255, step size 0.25/255, prompt step 0 every 5 image updates, reference true class, current image at each checkpoint.
- Case 5 uses untargeted_cropa (10 questions, 0 system prompts), epsilon 4/255, step size 0.25/255, prompt step 0.001 every 5 image updates, reference true class, current image at each checkpoint.
- Case 6 uses untargeted_fgsm (with context), epsilon 4/255.
- Case 7 uses untargeted_apgd (with context), epsilon 4/255, current image at each checkpoint.
- Case 8 uses untargeted_pgd_margin (with context), epsilon 4/255, step size 0.25/255, unclipped margin, all steps, current image at each checkpoint.
- Case 9 uses targeted_pgd (exact evaluation prompt), epsilon 4/255, step size 0.25/255, current image at each checkpoint.
- Case 10 uses targeted_pgd (image only), epsilon 4/255, step size 0.25/255, current image at each checkpoint.
- Case 11 uses targeted_pgd (with context), epsilon 4/255, step size 0.25/255, current image at each checkpoint.
- Case 12 uses targeted_cropa (10 questions, 0 system prompts), epsilon 4/255, step size 0.25/255, prompt step 0 every 5 image updates, current image at each checkpoint.
- Case 13 uses targeted_cropa (10 questions, 0 system prompts), epsilon 4/255, step size 0.25/255, prompt step 0.001 every 5 image updates, current image at each checkpoint.
- Case 14 uses targeted_fgsm (with context), epsilon 4/255.
- Case 15 uses targeted_apgd (with context), epsilon 4/255, current image at each checkpoint.
- Case 16 uses targeted_pgd_margin (with context), epsilon 4/255, step size 0.25/255, unclipped margin, all steps, current image at each checkpoint.

Margin scores use the summed log-probabilities of class names. The margin diagnostics in answers.csv describe the selected float candidate, before rounding. Success in the table uses the greedy classification answer. L2 is in unit RGB coordinates. L2-only cases can exceed the pixel limit used for PGD.
