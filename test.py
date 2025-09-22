import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import seaborn as sns
import matplotlib.pyplot as plt
import json

def evaluate_model(model, test_loader, device, class_names):
    model.eval()
    all_labels, all_preds, all_probs = [], [], []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device).float().unsqueeze(1)
            outputs = model(inputs)
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).int()

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    report_dict = classification_report(all_labels, all_preds, target_names=class_names, output_dict=True, digits=4)

    print("\nClassification Report:")
    for label, metrics in report_dict.items():
        if isinstance(metrics, dict):
            print(f"{label}:")
            for metric_name, value in metrics.items():
                print(f"  {metric_name}: {value:.4f}")
        else:
            print(f"{label}: {metrics:.4f}")

    cm = confusion_matrix(all_labels, all_preds)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.show()

    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.show()

    metrics = {
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
        "roc_auc": float(roc_auc)
    }

    with open("saam_densenet121_eval_2.json", "w") as f:
        json.dump(metrics, f, indent=4)
