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
python main.py    --model efficientformerv2_l    --finetune /home/zain-ali/Documents/skin_analysis/Skin_analysis/weights/eformer_l_450.pth    --data-set DERMNET    --data-path /home/zain-ali/Documents/skin_analysis/Skin_analysis/dataset/dermnet    --epochs 100    --batch-size 4    --lr 1e-3    --smoothing 0.1    --distillation-type none    --device cpu    --output_dir ./checkpoints/phase1_dermnet
```

### Phase 2 (Next Step)
```bash
python main.py \
   --model efficientformerv2_l \
   --data-set JOINT \
   --dermnet-path /home/zain-ali/Documents/skin_analysis/Skin_analysis/dataset/dermnet \
   --ham-path /home/zain-ali/Documents/skin_analysis/Skin_analysis/dataset/ham10000 \
   --finetune ./checkpoints/phase1_dermnet/YOUR_BEST_CHECKPOINT.pth \
   --epochs 60 \
   --batch-size 4 \
   --lr 2e-4 \
   --smoothing 0.1 \
   --distillation-type none \
   --device cpu \
   --mixup 0 \
   --cutmix 0 \
   --derm-weight 0.6 \
   --output_dir ./checkpoints/phase2_joint
```

---

## Mobile Target
* **Inference Speed:** ~1.6ms on mobile NPUs.
* **Export Formats:** ONNX, CoreML (via `toolbox.py`).

To train with dinov2
```
python main.py   --model custom_dinov2_base   --data-set DERMNET   --data-path ./dataset/dermnet   --epochs 100   --batch-size 8   --lr 1e-4   --warmup-epochs 0   --min-lr 1e-5   --weight-decay 1e-4   --clip-grad 1.0   --clip-mode norm   --distillation-type none   --output_dir ./output_dinov2
```