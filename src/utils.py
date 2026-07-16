# Utility functions for plotting, YAML config parsing, seeding, and metrics.

import os
import random

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def load_config(config_path):
    """
    Load configurations from a YAML file.
    """
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def seed_everything(seed=42):
    """
    Seed python/numpy/torch (CPU + all CUDA devices) for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def plot_training_curves(train_losses, val_losses, output_path):
    """
    Plot and save training/validation loss curves.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.plot(train_losses, label='train')
    plt.plot(val_losses, label='val')
    plt.xlabel('epoch')
    plt.ylabel('loss')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_confusion_matrix(cm, classes, output_path):
    """
    Plot and save a confusion matrix.
    """
    cm = np.asarray(cm)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap='Blues')
    plt.colorbar()
    plt.xticks(range(len(classes)), classes, rotation=45)
    plt.yticks(range(len(classes)), classes)
    thresh = cm.max() / 2 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha='center', va='center',
                      color='white' if cm[i, j] > thresh else 'black')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def compute_metrics(y_true, y_pred, class_names):
    """
    Accuracy plus per-class precision/recall/F1, with Macro-F1 computed only
    over classes present in y_true (the paper's "present-class" protocol,
    needed because e.g. Healthy is absent from the [70,100]% TTF test slice).
    Also returns a full len(class_names) x len(class_names) confusion matrix.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    present = sorted(set(y_true.tolist()))

    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=present, zero_division=0)
    macro_f1 = float(np.mean(f1)) if len(f1) > 0 else 0.0

    per_class = {}
    for i, label in enumerate(present):
        per_class[class_names[label]] = {
            'precision': float(precision[i]),
            'recall': float(recall[i]),
            'f1': float(f1[i]),
            'support': int(support[i]),
        }

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    return {
        'accuracy': float(acc),
        'macro_f1_present': macro_f1,
        'present_classes': [class_names[label] for label in present],
        'per_class': per_class,
        'confusion_matrix': cm.tolist(),
    }
