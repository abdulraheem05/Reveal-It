<div align="center">

<img src="./docs/images/revealit-logo.png" alt="Reveal It Logo" width="800">

<br><br>

[![Python](https://img.shields.io/badge/Python-3.x-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Librosa](https://img.shields.io/badge/Librosa-Audio_Processing-5B8C5A.svg)](https://librosa.org/)
[![CNN](https://img.shields.io/badge/CNN-Audio_Classification-8A2BE2.svg)]()
[![ONNX](https://img.shields.io/badge/ONNX-Export_Ready-005CED.svg?logo=onnx&logoColor=white)](https://onnx.ai/)
[![Research](https://img.shields.io/badge/Research-Acoustic_Security-00A86B.svg)]()

<br>

**An audio-based deep learning approach to identifying individual keyboard keystrokes.**

</div>

Reveal It is a deep learning research project that explores keyboard sound recognition using audio signal processing and Convolutional Neural Networks (CNNs).

The system analyses short audio recordings of individual keystrokes and predicts which character was pressed. It uses Mel spectrograms to represent keyboard sounds and trains separate CNN models for different keyboard platforms.

The project explores how audio preprocessing, automatic keystroke segmentation and data augmentation can contribute to more robust acoustic keystroke classification.

**Dataset:** [Multi-Keyboard Acoustic (MKA) Datasets — Version 4](https://data.mendeley.com/datasets/bpt2hvf8n3/4)

**Best recorded test accuracy:** 90.56% — HP keyboard model.


## How it works

The project follows an audio-processing and classification pipeline.

```mermaid
flowchart TD
    A[MKA Dataset] --> B[Audio Inspection]
    B --> C[Keystroke Segmentation]
    C --> D[Waveform Augmentation]
    D --> E[Mel Spectrogram Extraction]
    E --> F[Train / Validation / Test Split]
    F --> G[Online Spectrogram Augmentation]
    G --> H[CNN Training]
    H --> I[Platform-Specific Models]
    I --> J[Keystroke Classification]
```

Each platform is trained independently, producing four separate CNN models for HP, Lenovo, Mac and MSI keyboards.

## Dataset

The project uses the **Multi-Keyboard Acoustic (MKA) Datasets**, published by Karwan Mahdi Rawf and Ayub Abdulrahman.

The dataset contains keyboard recordings from six platforms:

1. HP
2. Lenovo
3. MSI
4. Mac
5. Messenger
6. Zoom

The dataset provides raw recordings, segmented WAV files, feature matrices and metadata.

This project currently focuses on four platforms: HP, Lenovo, Mac and MSI.

The classification task covers **36 character classes**: digits 0–9 and lowercase letters a–z.


## Audio preprocessing and segmentation

Raw keyboard recordings contain multiple keystrokes, background noise and silent intervals. Before training, individual keystrokes need to be isolated.

A custom segmentation pipeline was developed using Root Mean Square (RMS) energy and peak detection.

The processing steps include:

1. Converting stereo recordings into mono.
2. Calculating RMS energy over short audio frames.
3. Applying Gaussian smoothing to reduce fluctuations.
4. Detecting keystroke peaks using an adaptive prominence threshold.
5. Extracting fixed-duration audio segments around detected peaks.

The final segmentation configuration uses a 130 ms pre-onset window and a 300 ms post-onset window, producing approximately 430 ms segments.

![Keystroke Segmentation](./docs/images/keystroke-segmentation.png)

## Data augmentation

The original recordings provide a relatively limited number of individual keystroke samples. Data augmentation was introduced to expose the model to variations of the same keypress.

Each original training segment generates three additional audio variations:

| Technique | Purpose |
|---|---|
| Time shifting | Introduces small timing variations |
| Gain variation | Simulates volume differences |
| Gaussian noise | Introduces background noise variations |

This expands each original training segment into four WAV samples, including the original.

These transformations encourage the CNN to recognise patterns that remain consistent despite small changes in timing, frequency information and recording conditions.

![Data Augmentation](./docs/images/data-augmentation.png)

**Why augmentation matters:** Instead of repeatedly learning from identical audio representations, the model encounters variations of each keystroke. This is intended to reduce sensitivity to recording-specific characteristics and improve generalization.



## Mel spectrogram extraction

Before entering the CNN, each audio segment is converted into a log-Mel spectrogram using Librosa.

A Mel spectrogram represents how audio energy is distributed across frequency bands over time, allowing the CNN to learn acoustic patterns associated with different keystrokes.

**Feature extraction configuration:**

| Parameter | Value |
|---|---:|
| Sample rate | 22,050 Hz |
| Segment duration | 0.43 seconds |
| FFT size | 1,024 |
| Hop length | 256 |
| Mel bands | 64 |
| Frequency range | 0–10,000 Hz |
| Input representation | Log-Mel spectrogram |
| Input dimensions | 64 × 38 |

The spectrograms are standardized using the training dataset's mean and standard deviation.

![Mel Spectrogram](./docs/images/mel-spectrogram.png)

## CNN architecture

A custom CNN architecture named `KeystrokeCNN` is implemented using PyTorch.

The network learns spatial patterns in the Mel spectrograms through four convolutional blocks.

Each block contains:

- Two 3 × 3 convolutional layers.
- Batch normalization.
- ReLU activation.
- Max pooling.
- Dropout.

The feature extractor uses progressively increasing channel sizes: 32, 64, 128 and 256.

Adaptive average pooling reduces the extracted feature maps to a fixed-size representation before the final fully connected classification layer.

| Component | Configuration |
|---|---|
| Input | 1 × 64 × 38 |
| Convolutional blocks | 4 |
| Channels | 32, 64, 128, 256 |
| Activation | ReLU |
| Normalization | BatchNorm2d |
| Pooling | MaxPool2d + AdaptiveAvgPool2d |
| Classifier | Fully connected |
| Output classes | 36 |
| Trainable parameters | 1,181,892 |

The final layer produces 36 output logits, representing the predicted scores for each character class.

## Training and experiments

Four independent models were trained, one for each keyboard platform.

### Dataset splitting

The dataset is divided into training, validation and testing subsets using a 70:15:15 split.

| Split | Percentage |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Testing | 15% |

The original segments are split before augmentation. Only training samples receive offline augmentation, preventing augmented copies of training samples from entering the validation or test sets.

### Training configuration

| Setting | Value |
|---|---|
| Framework | PyTorch |
| Optimizer | AdamW |
| Learning rate | 0.003 |
| Weight decay | 0.01 |
| Loss function | CrossEntropyLoss |
| Label smoothing | 0.1 |
| Batch size | 32 |
| Maximum epochs | 60 |
| Early stopping patience | 15 |
| LR scheduler | OneCycleLR |
| Random seed | 42 |

The best checkpoint is selected based on validation accuracy. Early stopping prevents unnecessary training when validation performance stops improving.

## Model evaluation

The trained models are evaluated using Top-1, Top-3 and Top-5 accuracy, alongside classification reports and confusion matrices.

### Test results

| Keyboard platform | Top-1 | Top-3 | Top-5 |
|---|---:|---:|---:|
| HP | **90.56%** | **99.44%** | **100.00%** |
| Lenovo | 85.00% | 93.33% | 94.44% |
| MSI | 80.19% | 85.99% | 87.92% |
| Mac | 73.48% | 92.82% | 95.58% |

**Top-1 accuracy** measures whether the highest-scoring prediction is correct.

**Top-3 and Top-5 accuracy** measure whether the correct character appears among the model's three or five highest-scoring predictions.

The HP model achieved the strongest Top-1 performance, while the Mac model showed greater difficulty distinguishing certain character classes


## Saved models and ONNX conversion

The project saves trained models as PyTorch `.pt` files.

The uploaded model checkpoints are:

```text
models/
├── hp_cnn_best.pt
├── Lenovo_cnn_best.pt
├── Mac_cnn_best.pt
└── MSI_cnn_best.pt
```

### What is stored in the `.pt` files?

The current `*_cnn_best.pt` files contain the trained model's **state dictionary**.

A state dictionary stores the learned parameters of the neural network, including:

- Convolutional layer weights and biases.
- Batch normalization parameters.
- Fully connected layer weights and biases.
- Other learned model parameters.

It does not contain the complete model architecture or the entire preprocessing pipeline.

The training notebooks also implement a separate `*_cnn_final.pt` checkpoint format containing additional information:

- Model state dictionary.
- Class-to-index mapping.
- Index-to-class mapping.
- Mel spectrogram normalization mean and standard deviation.
- Audio preprocessing configuration.
- Test accuracy.

### Future ONNX conversion

ONNX (Open Neural Network Exchange) provides a portable format for exporting trained neural networks and running them through compatible inference runtimes.

The existing PyTorch checkpoints can be converted to ONNX by reconstructing the same `KeystrokeCNN` architecture, loading its weights and exporting a sample input.

Example:

```python
import torch
from model import KeystrokeCNN

# Reconstruct the trained architecture
model = KeystrokeCNN(num_classes=36)

# Load the trained weights
state_dict = torch.load(
    "models/hp_cnn_best.pt",
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(state_dict)
model.eval()

# Example Mel spectrogram input
dummy_input = torch.randn(1, 1, 64, 38)

# Export to ONNX
torch.onnx.export(
    model,
    dummy_input,
    "models/hp_cnn.onnx",
    input_names=["mel_spectrogram"],
    output_names=["predictions"],
    dynamic_axes={
        "mel_spectrogram": {0: "batch_size"},
        "predictions": {0: "batch_size"}
    },
    opset_version=17
)
```

The same process can be repeated for the Lenovo, Mac and MSI models.

**Note:** The ONNX model accepts preprocessed, normalized Mel spectrograms. Audio loading, segmentation, Mel spectrogram extraction and normalization must also be implemented in the surrounding inference pipeline. Exporting the CNN alone does not automatically export those preprocessing steps.

ONNX conversion is documented as a potential future deployment path; ONNX models have not been generated or deployed as part of the current project.

## Deployment and privacy considerations

This project is currently focused on research, model development and offline evaluation.

Keyboard audio can potentially expose sensitive information, including passwords and private communications. Collecting or analysing such recordings raises important privacy, consent, authorization and legal considerations.

Any future practical implementation would require an explicitly authorized recording environment, informed consent, appropriate data handling and compliance with applicable privacy and cybersecurity laws.

## Limitations and future work

- Only four of the six MKA platforms currently have trained models.
- A controlled augmentation ablation study is needed to measure the individual impact of each augmentation method.
- Segmentation accuracy requires independent ground-truth evaluation.
- Test sets are relatively small, with limited samples per character.
- Independent recording-session evaluation is needed to establish stronger generalization.
- Cross-platform keyboard recognition has not yet been evaluated.
- Live inference and ONNX deployment remain future work.


Raw recordings and processed datasets are not included in the repository.

## Acknowledgements

- **Dataset:** [Multi-Keyboard Acoustic (MKA) Datasets](https://data.mendeley.com/datasets/bpt2hvf8n3/4) — Karwan Mahdi Rawf and Ayub Abdulrahman.
- [PyTorch](https://pytorch.org/) — Deep learning framework.
- [Librosa](https://librosa.org/) — Audio analysis and feature extraction.
- [ONNX](https://onnx.ai/) — Neural network interoperability and model export.
