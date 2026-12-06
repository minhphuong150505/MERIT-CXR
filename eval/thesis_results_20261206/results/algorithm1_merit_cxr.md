# Algorithm 1: Inference Process of MERIT-CXR

**Require:** Frontal chest radiograph **X**_front, optional lateral radiograph **X**_lat, optional clinical indication **I** and strictly earlier prior `FINDINGS` **R**_prior  
**Ensure:** Generated `FINDINGS` report **R**, three-class abnormality predictions **F** ∈ {Negative, Positive, Uncertain}^14, stacked attention maps **A**

1. **Step 1: Multi-Backbone Visual Feature Extraction (Frontal)**
2. **V** ← Extract and project 296 shared visual tokens (1408-d) from **X**_front using BioViL-T (448), PubMedCLIP (224), and MedCLIP-Swin (224)
3. **Step 2: Visual Token Compression via META-Former**
4. **Q**_M ← Cross-attend visual tokens **V** with 32 learned query embeddings via META-Former (Q-Former)
5. **Step 3: Frontal Three-Class Abnormality Classification via MHCAC (OFF)**
6. **E′** ← Extract generalized abnormality features from **V** using 8 common expert tokens **E**_common
7. **P** ← Extract 14 finding-specific pooled representations from **E′** using specialized expert tokens **Q**
8. **p**^OFF ← softmax(MLP(**P**)) ∈ Δ_3^14 *(3-class probabilities: Negative / Positive / Uncertain)*
9. **Step 4: Output-Level R1 Lateral Expert Residual Stacking (Paired Frontal+Lateral Studies Only)**
10. **if** **X**_lat is present (PL study) **then**
11. &nbsp;&nbsp;&nbsp;&nbsp;**p**^lat ← Predict 3-class probabilities from **X**_lat via MedCLIP-Swin + LoRA lateral expert (3 seeds × 2 folds)
12. &nbsp;&nbsp;&nbsp;&nbsp;**z**_f ← log **p**_f^OFF + *a*_f log **p**_f^lat + **b**_f, with 0 ≤ *a*_f ≤ 3 fitted on validation PL
13. &nbsp;&nbsp;&nbsp;&nbsp;**p** ← softmax(**z**)
14. **else**
15. &nbsp;&nbsp;&nbsp;&nbsp;**p** ← **p**^OFF *(single-view / non-PL studies remain bit-identical to OFF)*
16. **end if**
17. **F**_argmax ← argmax_c **p**_{f,c} *(Stage-1 paper-protocol classification)*; **F**_cue ← apply validation cutpoints (*t*_{1,f}, *t*_{2,f}) to **p** *(Stage-2 cues)*
18. **Step 5: Context- and Abnormality-Guided Soft Prompt Construction**
19. **S** ← Integrate linearly projected visual tokens *W*_proj **Q**_M with calibrated P/N/U cues **F**_cue, clinical indication **I**, and prior `FINDINGS` **R**_prior
20. **Step 6: Radiology Report Generation via MedGemma 1.5 4B (4-bit NF4 + QLoRA)**
21. **R** ← Generate `FINDINGS` report from **S** via MedGemma 1.5 4B QLoRA (beam search = 4, length penalty = 2.0)
22. **Step 7: Attention Map Extraction**
23. **A** ← Retrieve and stack 6-layer MHCAC cross-attention maps for visual interpretability
24. **return** **R**, **F**_argmax, **A**
