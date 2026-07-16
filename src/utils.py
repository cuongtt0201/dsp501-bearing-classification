# Utility functions for plotting, YAML config parsing, and directory management.

import yaml

def load_config(config_path):
    """
    Load configurations from a YAML file.
    """
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def plot_training_curves(train_losses, val_losses, output_path):
    """
    Plot and save training/validation loss curves.
    """
    pass

def plot_confusion_matrix(cm, classes, output_path):
    """
    Plot and save confusion matrix.
    ```
    """
    pass
