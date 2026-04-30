## EfficientFormerV2: Skin Disease Foundation Model

This project implements a multi-phase transfer learning pipeline to create a mobile-optimized dermatology model using **EfficientFormerV2-S2**.

---

## Training Roadmap

1.  **Phase 1: DermNet (Clinical Diversity)** **COMPLETE**
    * **Goal:** Build a robust feature extractor using 23 classes of naked-eye/smartphone images.
    * **Result:** 42.3% Top-1 Accuracy / 75.4% Top-5 Accuracy.
2.  **Phase 2: HAM10000 (Medical Precision)** **NEXT**
    * **Goal:** Fine-tune on 7 classes of biopsy-proven dermoscopy images.
3.  **Phase 3: PAD-UFES-20 (Edge Adaptation)** **PLANNED**
    * **Goal:** Final calibration using smartphone images and patient metadata.

---

## Phase 1 Summary
* **Architecture:** EfficientFormerV2-S2 (12.1M params)
* **Loss:** Focal Loss ($\gamma=2.0$) for class imbalance, Distillation loss
* **Technique:** Sliced ImageNet head; initialized 23-way classifier.
* **Environment:** PyTorch 2.11 / CUDA training.

---

## Execution Commands

### Phase 1 (ongoing)
```bash
python main.py --model custom_eformerv2_s2 --finetune ./weights/eformer_s2_450.pth --data-set DERMNET --data-path ./dataset/dermnet --epochs 50 --batch-size 16 --lr 1e-4 --distillation-type none
```

### Phase 2 (Next Step)
```bash
python main.py --model custom_eformerv2_s2 --finetune ./weights/phase1_results/dermnet_best.pth --data-set HAM10000 --data-path ./dataset/ham10000 --epochs 50 --lr 5e-5 --distillation-type none
```

---

## Mobile Target
* **Inference Speed:** ~1.6ms on mobile NPUs.
* **Export Formats:** ONNX, CoreML (via `toolbox.py`).