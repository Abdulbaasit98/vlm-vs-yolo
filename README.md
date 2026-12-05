# VLM vs YOLO: yes/no object questions on COCO images

A small, measured comparison between a vision-language model and a detector on a question both can answer:
"Is there a person / car / bus / truck in this image?"

- **YOLOv8n**: yes if the class is detected with confidence at least 0.25.
- **Qwen2-VL-2B-Instruct**: answers the question in words; an answer starting with "yes" counts as yes.
- **Ground truth**: COCO val2017 labels (yes if at least one instance of the class is labelled).
- **Data**: 300 images sampled once with seed 0.

Reported: precision, recall and F1 per class, latency (YOLO per image, VLM per question), and every
disagreement with the ground truth in `results/errors.csv` for error analysis.

## Results (Tesla T4, 300 images, 1,200 yes/no answers per system)

| Class | Images with class | YOLO P | YOLO R | YOLO F1 | VLM P | VLM R | VLM F1 |
|---|---|---|---|---|---|---|---|
| person | 164 | 0.975 | 0.957 | 0.966 | 0.988 | 0.976 | 0.982 |
| car | 31 | 0.926 | 0.806 | 0.862 | 0.800 | 0.903 | 0.848 |
| bus | 12 | 0.900 | 0.750 | 0.818 | 0.857 | 1.000 | 0.923 |
| truck | 18 | 0.812 | 0.722 | 0.765 | 0.824 | 0.778 | 0.800 |

| | YOLOv8n | Qwen2-VL-2B |
|---|---|---|
| Wrong answers (of 1,200) | 31 | 25 |
| Latency | 8.1 ms per image, all classes at once | 325.9 ms per question (1.3 s per image for 4 questions) |

What the numbers say:
- Accuracy is close: the VLM makes 25 wrong answers and YOLO 31. The VLM is slightly better on person (F1 0.982 vs 0.966).
- They fail differently. YOLO mostly misses objects (more false negatives); the VLM's main weakness is saying "yes" to cars that are not labelled (7 false positives).
- The errors barely overlap: of the 47 answers where at least one system was wrong, YOLO alone was wrong in 22, the VLM alone in 16, and both in 9. That suggests a cheap detector plus a VLM check on uncertain cases could beat either one.
- Speed is the real gap: answering the same four questions takes the VLM about 161 times longer per image than YOLO on the same GPU. For simple presence questions on video, a detector is the practical choice; the VLM is worth its cost where a fixed class list is not enough.

Run it yourself:

https://colab.research.google.com/github/Abdulbaasit98/vlm-vs-yolo/blob/main/vlm_vs_yolo_colab.ipynb

Files: `results/vlm_vs_yolo.json` (all metrics), `results/errors.csv` (every disagreement with the ground truth, with the VLM's raw answer).

## Limits

- COCO counts tiny or heavily occluded objects as present, so both systems will miss some of them. The error file is meant to show which kind of miss each system makes.
- YOLO answers all classes in one pass, while the VLM needs one question per class, so their latencies measure different amounts of work.
- Bus (12 images) and truck (18 images) have few positives, so one or two answers move their precision and recall a lot. Person (164) and car (31) are the more reliable comparisons.
- One run on one GPU (T4, float16). YOLO latency is plain PyTorch, not a TensorRT engine.
