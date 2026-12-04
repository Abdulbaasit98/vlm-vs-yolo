# VLM vs YOLO: yes/no object questions on COCO images

A small, measured comparison between a vision-language model and a detector on a question both can answer:
"Is there a person / car / bus / truck in this image?"

- **YOLOv8n**: yes if the class is detected with confidence at least 0.25.
- **Qwen2-VL-2B-Instruct**: answers the question in words; an answer starting with "yes" counts as yes.
- **Ground truth**: COCO val2017 labels (yes if at least one instance of the class is labelled).
- **Data**: 300 images sampled once with seed 0.

Reported: precision, recall and F1 per class, latency (YOLO per image, VLM per question), and every
disagreement with the ground truth in `results/errors.csv` for error analysis.

## Status

Planned. No results yet. Run the notebook to produce them:

https://colab.research.google.com/github/Abdulbaasit98/vlm-vs-yolo/blob/main/vlm_vs_yolo_colab.ipynb

## Limits (known before running)

- COCO counts tiny or heavily occluded objects as present, so both systems will miss some of them. The error file is meant to show which kind of miss each system makes.
- YOLO answers all classes in one pass, while the VLM needs one question per class, so their latencies measure different amounts of work.
