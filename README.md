# Multimodal Visual Question Answering with LongCLIP and Qwen3

An end-to-end **Multimodal Visual Question Answering system** that combines image understanding, textual reasoning, multimodal alignment, and multiple-choice answer prediction.

The project first reconstructs missing image–question associations using caption-based retrieval with LongCLIP. It then develops a LLaVA-style architecture that connects a frozen LongCLIP vision encoder with the Qwen3-0.6B language model through trainable multimodal projectors and LoRA adapters.

The system receives:

```text
Image
+
Multiple-choice question
+
Four answer options
        ↓
Predicted answer: A / B / C / D
```

A series of controlled experiments investigates how visual representations should be projected, conditioned on the question, and integrated into the language model. The project also evaluates data augmentation and ensemble learning, achieving a final validation accuracy of **68.94%**.

---

## Repository Structure

```text
MULTIMODAL_QA/
├── multimodal_QA.ipynb
├── Report.pdf
└── README.md
```

### [`multimodal_QA.ipynb`](./multimodal_QA.ipynb)

Contains the complete implementation and experimental pipeline, including:

- dataset loading and preprocessing;
- image–caption alignment with LongCLIP;
- reconstruction of missing image–question associations;
- global cosine-similarity retrieval;
- region-based image reranking;
- frozen LongCLIP visual encoding;
- Qwen3-0.6B language-model integration;
- Transformer-inspired multimodal projection;
- LoRA adaptation of Qwen;
- multiple-choice classification using A/B/C/D token logits;
- hyperparameter optimization;
- gated residual projection;
- self-attention and cross-attention experiments;
- question-aware visual representations;
- dual-path multimodal fusion;
- option-shuffle data augmentation;
- top-three checkpoint ensemble learning;
- validation and error analysis.

### [`Report.pdf`](./Report.pdf)

Provides the full technical discussion of:

- the problem formulation;
- architectural motivation;
- multimodal alignment strategy;
- training configuration;
- experimental methodology;
- quantitative results;
- negative experimental findings;
- limitations and final model selection.

---

# Project Overview

The project addresses two connected multimodal-learning problems.

## 1. Image–Question Association Reconstruction

The validation and test datasets initially contained images and multiple-choice questions without explicit information linking each question to its corresponding image.

Captions were therefore used as textual retrieval queries to recover the missing image associations.

The task was formulated as:

```text
Caption
   ↓
LongCLIP text embedding
   ↓
Similarity against all LongCLIP image embeddings
   ↓
Most similar image
```

## 2. Multiple-Choice Visual Question Answering

After reconstructing the image associations, the project trains a multimodal model that jointly processes:

- an image;
- a natural-language question;
- four candidate answers.

The model predicts the most appropriate option:

```text
A, B, C, or D
```

The system combines the visual representation capabilities of LongCLIP with the language understanding and reasoning capabilities of Qwen3.

---

# Task 1 — Image–Caption Alignment

The first task recovers the missing associations between images and multiple-choice questions in the validation and test sets.

The assignment restricts the alignment process to:

```text
AlpachinoNLP/LongCLIP-ViT-B-32
```

No additional pretrained vision-language retrieval models are used.

---

## Global LongCLIP Retrieval

LongCLIP follows a dual-encoder architecture:

```text
Image → Vision encoder → Image embedding
Caption → Text encoder → Caption embedding
```

Both representations are projected into a shared multimodal embedding space.

All embeddings are L2-normalized, allowing cosine similarity to be computed through their dot product.

For every caption, the selected image is:

```text
argmax cosine(caption_embedding, image_embedding)
```

## Baseline Alignment Result

The global LongCLIP retrieval method achieved:

```text
Validation alignment accuracy: 99.83%
```

This demonstrated that global image and caption embeddings were sufficient to reconstruct nearly every missing association.

---

# Fine-Grained Alignment Error Analysis

The only validation error involved two visually similar antique pocket watches.

LongCLIP correctly identified the semantic category but selected the wrong instance.

The caption contained details such as:

- a gold-coloured case;
- an attached chain;
- Roman numerals;
- a secondary hand;
- the word `QUARTZ`.

The global representation captured that the image contained a pocket watch but was less effective at preserving the fine-grained attributes needed to distinguish between similar candidates.

This reveals a limitation of global dual-encoder retrieval:

```text
Strong semantic-category recognition
does not always imply
strong instance-level discrimination.
```

---

# Region-Based Reranking

A second-stage reranker was developed to investigate whether local visual evidence could correct ambiguous global retrieval results.

The method follows an Information Retrieval-style architecture:

```text
Fast global retrieval
        ↓
Top candidate images
        ↓
Fine-grained region reranking
```

## Caption Decomposition

Each caption is divided into overlapping textual fragments.

Examples include:

```text
gold-coloured case
attached chain
Roman numerals
word QUARTZ
```

## Image Region Extraction

Candidate images are divided using multiple grids:

```text
2 × 2
3 × 3
4 × 4
5 × 5
```

The full image is also retained as a global region.

## Fine-Grained Matching

Each caption fragment is compared with every candidate-image region.

For each fragment, the highest region similarity is retained. These fragment-level scores are then aggregated and combined with the original global LongCLIP score.

## Reranking Result

The region-based method corrected the remaining validation error and achieved:

```text
Validation alignment accuracy: 100.00%
```

However, its behaviour depended on manually selected:

- activation thresholds;
- similarity margins;
- grid configurations;
- caption chunk sizes;
- reranking weights;
- candidate-replacement criteria.

Because these values were tuned only on the validation set, the more robust global LongCLIP method was retained for test-set reconstruction to reduce the risk of overfitting.

---

# Task 2 — LLaVA-Style Multimodal VQA

The second task develops a multimodal VQA model using:

```text
Frozen LongCLIP vision encoder
+
Trainable multimodal projector
+
Frozen Qwen3-0.6B
+
Trainable LoRA adapters
```

The architecture follows the general principle of LLaVA-style models, where image representations are transformed into visual tokens compatible with the language model.

---

# Multimodal Alignment Problem

LongCLIP and Qwen operate in different representation spaces.

```text
LongCLIP visual features → LongCLIP embedding dimension
Qwen text features       → Qwen hidden dimension
```

The visual features cannot be passed directly into Qwen.

A trainable multimodal projector is therefore required to:

1. process the LongCLIP visual tokens;
2. refine or select useful visual information;
3. map the representations into the Qwen hidden space;
4. produce Qwen-compatible visual tokens.

The projector is treated as a modality adapter rather than only a dimensionality-conversion layer.

---

# Baseline Transformer-Inspired Projector

The baseline projector allows visual tokens to interact before they enter Qwen.

Its architecture contains:

```text
LongCLIP visual tokens
        ↓
Layer Normalization
        ↓
Multi-Head Self-Attention
        ↓
Residual Connection
        ↓
Layer Normalization
        ↓
Feed-Forward MLP
        ↓
Residual Connection
        ↓
Linear Projection
        ↓
Qwen-compatible visual tokens
```

## Self-Attention

Visual self-attention allows every visual token to attend to the other image tokens.

This enables the projector to model contextual relationships between different image regions.

## Feed-Forward Refinement

The MLP contains:

```text
Linear expansion to 4 × d
GELU
Dropout
Linear projection back to d
```

## Residual Connections

Residual pathways preserve the original pretrained LongCLIP representations while allowing the projector to learn useful refinements.

---

# LoRA Adaptation of Qwen

Although the projector translates visual features into the Qwen hidden space, Qwen was pretrained only on textual inputs.

LoRA adapters are therefore introduced to allow limited multimodal adaptation without fully fine-tuning the complete language model.

## LoRA Configuration

| Parameter | Value |
|---|---:|
| LoRA rank | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |

LoRA adapters are applied to:

```text
q_proj
k_proj
v_proj
o_proj
gate_proj
up_proj
down_proj
```

This allows both Qwen's attention and feed-forward components to adapt to visual-token inputs.

Only the following components are optimized:

```text
Multimodal projector
+
Qwen LoRA adapters
```

The following components remain frozen:

```text
LongCLIP encoder
+
Original Qwen parameters
```

---

# Multiple-Choice Classification

The VQA task is formulated as four-class supervised classification rather than open-ended generation.

Each example is converted into a prompt:

```text
Use the image to choose the single best option.

Question: ...

Options:
A. ...
B. ...
C. ...
D. ...

Answer:
```

The projected visual embeddings are concatenated before the prompt embeddings:

```text
Visual tokens
+
Question and option tokens
```

After passing the complete multimodal sequence through Qwen, only the next-token logits corresponding to:

```text
A
B
C
D
```

are retained.

The final output is a four-dimensional vector, and training uses cross-entropy loss over the four answer candidates.

---

# Baseline Training Configuration

| Hyperparameter | Value |
|---|---:|
| Batch size | 5 |
| Epochs | 3 |
| Optimizer | AdamW |
| Learning rate | `1 × 10⁻⁴` |
| Validation frequency | Every 500 steps |
| Loss | Cross-entropy |

Whenever validation accuracy improved, the trainable projector and LoRA parameters were saved.

The baseline achieved:

```text
Validation accuracy: 66.42%
```

This confirmed that the system successfully learned a meaningful alignment between frozen LongCLIP visual representations and Qwen language representations.

---

# Task 3 — Performance Optimization

The optimization stage follows a controlled experimental methodology.

Each experiment modifies one part of the pipeline while keeping the remaining components fixed.

The experiments investigate:

- optimization strategy;
- projector architecture;
- visual self-attention;
- question-aware visual representations;
- cross-attention fusion;
- gated multimodal projection;
- dual-path fusion;
- training-data augmentation;
- checkpoint ensembling.

---

# Experiment 1 — Hyperparameter Optimization

The baseline used one learning rate for all trainable components.

However, the projector and LoRA adapters have different optimization requirements:

- the randomly initialized projector must learn a new visual-language mapping;
- LoRA operates on a pretrained language model and requires more conservative updates.

Separate learning rates were introduced:

```text
Projector learning rate: 2 × 10⁻⁴
LoRA learning rate:     1 × 10⁻⁴
```

Additional changes included:

- weight decay: `0.01`;
- cosine learning-rate decay;
- 3% warmup;
- gradient clipping with maximum norm `1.0`.

## Result

```text
66.42% → 66.70%
```

The numerical improvement was modest, but training became more stable. This configuration was adopted for subsequent experiments.

---

# Experiment 2 — Gated Residual Projector

The next experiment investigated whether a simpler projector could preserve useful visual information more effectively.

The Gated Residual Projector contains:

1. a nonlinear visual transformation;
2. a learned gating mechanism;
3. a direct residual projection.

The final representation is:

```text
projected = transformed_features × gate + residual_features
```

The gate determines which visual dimensions should be:

- emphasized;
- suppressed;
- preserved through the residual pathway.

## Result

```text
Validation accuracy: 67.61%
```

This significantly outperformed the more complex Transformer-style projector.

The result suggested that the projector's primary role may be:

```text
visual-language alignment
```

rather than:

```text
additional multimodal reasoning
```

Qwen already contains multiple attention layers capable of reasoning over the combined multimodal sequence.

---

# Experiment 3 — Gated Projection with Self-Attention

A hybrid projector combined:

- gated residual feature selection;
- visual self-attention;
- residual connections.

The expectation was that gating would remove irrelevant visual information before self-attention modeled contextual relationships.

However, the additional self-attention did not improve performance.

## Result

```text
Validation accuracy: 67.12%
```

The model remained below the simpler Gated Residual Projector.

This provided evidence that additional attention layers can introduce unnecessary transformations before the visual features reach the language model.

---

# Experiment 4 — Question-Aware Cross-Attention Fusion

Previous architectures produced the same visual features regardless of the question.

However, different questions require attention to different aspects of an image:

```text
colour
count
action
object identity
spatial relationship
```

To create question-aware visual representations, the architecture uses both LongCLIP encoders:

```text
Image → LongCLIP vision encoder
Question and options → LongCLIP text encoder
```

Cross-attention is then applied using:

```text
Visual tokens = Queries
Textual tokens = Keys and Values
```

This allows each visual token to attend to the parts of the question most relevant to its image region.

The resulting features are:

```text
Question-conditioned visual representations
```

## Result

```text
Validation accuracy: 67.33%
```

The method approached the performance of the Gated Residual Projector despite using a simpler final projection layer.

This demonstrated that improving the visual representations before projection can be as important as improving the projector itself.

---

# Experiment 5 — Cross-Attention with Gated Projection

The two strongest ideas were then combined sequentially:

```text
Question-aware cross-attention
        ↓
Gated Residual Projector
        ↓
Qwen
```

The expectation was that cross-attention would identify relevant visual information and gating would selectively transfer it to Qwen.

Instead, performance decreased significantly.

## Result

```text
Validation accuracy: 64.70%
```

Possible explanations include:

- interference between fusion and gating;
- useful multimodal features being suppressed;
- excessive architectural complexity;
- insufficient training data for the increased number of trainable components;
- optimization difficulty.

This experiment demonstrated that individually successful modules do not necessarily remain effective when stacked together.

---

# Experiment 6 — Dual-Path Visual Fusion

Instead of applying one component after the other, the dual-path architecture preserves the two visual representations independently.

## Path 1

```text
Original LongCLIP features
        ↓
Gated Residual Projector
        ↓
Projected visual tokens
```

## Path 2

```text
Original LongCLIP features
+
LongCLIP text features
        ↓
Cross-attention fusion
        ↓
Question-aware visual tokens
```

The final sequence becomes:

```text
[Gated visual tokens]
+
[Question-aware visual tokens]
+
[Text tokens]
```

Qwen determines through its own attention mechanisms how much importance to assign to each visual stream.

## Result

```text
Validation accuracy: 67.03%
```

The dual-path design recovered most of the performance lost in the sequential combination, but it did not surpass the standalone Gated Residual Projector.

The two paths may contain partially redundant information while increasing sequence length and computational cost.

---

# Experiment 7 — Option-Shuffle Data Augmentation

After architectural improvements began to plateau, the project shifted toward data-centric optimization.

The multiple-choice formulation may contain answer-position biases. A model might learn that certain answer positions occur more frequently instead of relying entirely on image and question content.

For every training example, an additional sample was generated by randomly shuffling the answer options.

The correct label was recomputed so that it continued to point to the same answer content.

```text
Original options:  A, B, C, D
Shuffled options:  C, A, D, B
Correct label:     Recomputed
```

This doubles the training dataset while preserving the task semantics.

Additional training modifications included:

- mini-batch size: 4;
- gradient accumulation steps: 4;
- effective batch size: 16;
- early stopping;
- saving the top three validation checkpoints.

## Top Checkpoints

| Checkpoint | Validation accuracy |
|---|---:|
| Top 1 | **68.70%** |
| Top 2 | 68.03% |
| Top 3 | 67.97% |

The best single model achieved:

```text
Validation accuracy: 68.70%
```

This was a larger gain than those produced by several more complex architectural modifications.

---

# Experiment 8 — Top-Three Checkpoint Ensemble

The three strongest checkpoints were combined using soft voting.

Each checkpoint independently produces a probability distribution over:

```text
A, B, C, D
```

The distributions are averaged:

```text
Pensemble = (P1 + P2 + P3) / 3
```

The final prediction is:

```text
argmax(Pensemble)
```

Soft voting preserves each model's confidence scores and can reduce errors caused by variance between checkpoints.

## Final Result

```text
Validation accuracy: 68.94%
```

This represents the strongest result achieved in the project.

The improvement required:

- no additional training;
- no architectural modification;
- no additional model parameters.

---

# Experimental Results

| Experiment | Validation Accuracy |
|---|---:|
| Transformer-style baseline | 66.42% |
| Hyperparameter optimization | 66.70% |
| Gated Residual Projector | 67.61% |
| Gated Projector + Self-Attention | 67.12% |
| Question-Aware Cross-Attention | 67.33% |
| Cross-Attention + Gated Projector | 64.70% |
| Dual-Path Fusion | 67.03% |
| Gated Projector + Option Shuffle | 68.70% |
| Top-Three Ensemble | **68.94%** |

---

# Final Model

The final selected system consists of:

```text
Image
  ↓
Frozen LongCLIP vision encoder
  ↓
Gated Residual Projector
  ↓
Qwen-compatible visual tokens
  ↓
Concatenation with question and answer-option embeddings
  ↓
Qwen3-0.6B with LoRA adapters
  ↓
A / B / C / D probability distribution
```

Training additionally uses:

```text
Option-shuffle data augmentation
```

Inference uses:

```text
Top-three checkpoint soft-voting ensemble
```

---

# Key Findings

The experiments demonstrate that:

- LongCLIP provides highly effective image–caption alignment representations.
- Global embedding retrieval achieved 99.83% alignment accuracy.
- Region-based reranking can recover fine-grained visual distinctions.
- Validation-specific reranking thresholds may not generalize reliably to unseen data.
- Frozen LongCLIP and Qwen can be connected effectively through a trainable multimodal projector.
- LoRA provides parameter-efficient adaptation of the language model.
- The design of the projector substantially affects multimodal performance.
- A simple Gated Residual Projector outperformed a more complex Transformer-style projector.
- Increasing architectural complexity does not automatically improve multimodal alignment.
- Question-aware visual features produced through cross-attention are beneficial.
- Combining strong modules sequentially can cause interference and reduce performance.
- Preserving representations in parallel is safer than forcing them through one shared transformation path.
- Data augmentation produced a larger improvement than most architectural modifications.
- Option shuffling reduced answer-position bias and improved semantic reasoning.
- Ensemble learning further improved robustness without additional training.
- Controlled experiments and negative results are essential for understanding multimodal architectures.

---

# Limitations

The project has several limitations:

- Validation and test image associations were initially unavailable.
- Region-based reranking relies on manually selected thresholds.
- The training dataset is relatively limited for complex multimodal architectures.
- LongCLIP and the base Qwen parameters remain frozen.
- Multiple-choice classification does not evaluate open-ended answer generation.
- Answer-token classification assumes that A, B, C, and D are represented consistently.
- Cross-attention and dual-path models introduce additional computational cost.
- Some experimental architectures may require more data or longer training.
- Option-shuffle augmentation changes answer ordering but not visual diversity.
- The ensemble requires loading several checkpoints during inference.
- Validation accuracy alone does not fully explain the model's reasoning errors.
- Fine-grained object counting, spatial reasoning, and visual attribute recognition remain challenging.

---

# Possible Extensions

Potential future improvements include:

- larger and more diverse VQA datasets;
- full fine-tuning of selected Qwen layers;
- adaptive visual-token selection;
- learned visual-token resampling;
- Perceiver-style multimodal projectors;
- region-aware visual encoders;
- object-detection-based visual tokens;
- question-guided region selection;
- multimodal contrastive pretraining;
- curriculum learning;
- visual and textual data augmentation;
- stronger language-model backbones;
- alternative CLIP-style vision encoders;
- calibration of answer probabilities;
- repeated-seed evaluation;
- model uncertainty analysis;
- question-type-specific evaluation;
- open-ended answer generation;
- explainable visual grounding;
- attention-map visualization;
- dynamic ensemble weighting.

---

# Technologies and Models

- Python
- PyTorch
- Hugging Face Transformers
- LongCLIP
- `AlpachinoNLP/LongCLIP-ViT-B-32`
- Qwen3-0.6B
- PEFT
- LoRA
- Vision-language models
- Visual Question Answering
- Multiple-choice classification
- Multimodal projection
- Multi-head self-attention
- Cross-attention
- Gated residual networks
- Dual-path multimodal fusion
- Image–text retrieval
- Cosine similarity
- Region-based reranking
- Data augmentation
- Ensemble learning
- AdamW
- Cosine learning-rate scheduling
- Mixed-precision training
- Jupyter Notebook

---

# Final Performance

```text
Image–caption alignment baseline: 99.83%
Image–caption alignment with reranking: 100.00%

Multimodal VQA baseline: 66.42%
Best single model: 68.70%
Final top-three ensemble: 68.94%
```