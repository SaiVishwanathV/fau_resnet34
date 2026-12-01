## FAU-ResNet34 (v4, default model)

FAU-ResNet34 is a modified FAU-Net for segmenting kidney, kidney tumor and kidney cyst in 2D CT
slices (KiTS23). It replaces the original small U-Net encoder with an ImageNet-pretrained ResNet34
and keeps the three attention modules of FAU-Net:

- **CCA** (cross-channel attention) on every skip connection,
- **MFF** (multi-level feature fusion) that combines the four skip levels at the 128x128 decoder stage,
- **SAM** (spatial attention) after every decoder block.

Input: one windowed 256x256 grayscale slice. Output: 4 classes (background, kidney, tumor, cyst).
The model has 24.5 M parameters. Predictions are averaged with the mirrored slice (flip averaging).

Test results (6,961 slices): Dice kidney 0.937, tumor 0.824, cyst 0.470, mean 0.744.
Cyst is the weakest class (rare and often confused with tumor).

This is a research prototype from a student project. It is not validated for clinical use and
must not be used for diagnosis.
