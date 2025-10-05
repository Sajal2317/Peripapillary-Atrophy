# Peripapillary-Atrophy
Direction Aware Hybrid Attention for Peripapillary Atrophy Detection
# Dependencies & Requirements:
- Python >= 3.8
- torch >= 1.12
- torchvision >= 0.13
- scikit-learn, seaborn, matplotlib, numpy
# Model Implementations
SelfAdaptiveAttention (model.py)

Combines channel and spatial attention:

Module 1 (Channel Interaction and Cross-Correlation): Channel Interaction Block, Cross Correlation Block

Module 2 (Spatial Focus Directional Cross-Axial Mapping): Direction Cross-axial Mapping Block, Spatial Focus Block

Gates between channel and spatial features for adaptive combination.

DenseNet121Attention
Extends pretrained DenseNet121 (torchvision), appends self-adaptive attention before classification head.

Attention Modules
Channel Interaction Block, Cross Correlation Block(ccic.py)
Emphasize important channels via learned convolutional and normalization operations.

Efficient variant uses adaptive kernel sizing.

Direction Cross-axial Mapping Block, Spatial Focus Block (sfdcm.py)
Focuses on significant spatial regions using convolutional, pooling, and normalization.
  
# Training (training.py)
Basic usage to launch training:

from training import train_model
from model import DenseNet121Attention
  
  #Setup model, loaders, criterion, optimizer, device
  model = DenseNet121Attention(num_classes)
  train_model(model, train_loader, val_loader, criterion, optimizer, device, num_epochs=100)

# Evaluation & Visualization (test.py)
Generate metrics and plots:

from test import evaluate_model

evaluate_model(model, test_loader, device, class_names)

Produces:

Classification report (precision, recall, f1)

Confusion matrix heatmap (seaborn)

ROC curve (matplotlib)

Saves results to JSON (for later use/citation)

# Usage Instructions
Download/clone repository and ensure all dependencies are installed.

Prepare your data in PyTorch DataLoader format.

Configure & initialize model as shown above.

Train using training.py, monitor console/logs.

Test/evaluate using test.py, review plots and metrics.

Modify model.py/class definitions to try different attention mechanisms.
