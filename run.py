"""
Main script for running the model training and evaluation.
This module handles the data loading, model training, and visualization.
"""

from typing import List, Tuple, Optional
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from monai.data import Dataset, ArrayDataset, CacheDataset
from tqdm import tqdm
import matplotlib.pyplot as plt

# Constants
BATCH_SIZE: int = 32
LEARNING_RATE: float = 0.001
NUM_EPOCHS: int = 100

def setup_data_loaders(
    train_dataset: Dataset,
    val_dataset: Dataset,
    batch_size: int = BATCH_SIZE
) -> Tuple[DataLoader, DataLoader]:
    """
    Set up data loaders for training and validation.
    
    Args:
        train_dataset: Training dataset
        val_dataset: Validation dataset
        batch_size: Batch size for data loading
        
    Returns:
        Tuple of training and validation data loaders
    """
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    return train_loader, val_loader

from tqdm import tqdm
import torch,torchvision
import torch.nn as nn
import matplotlib.pyplot as plt
from monai.data import Dataset, ArrayDataset, create_test_image_3d, DataLoader
from monai.data import CacheDataset
from torch.utils.data import random_split
import torchvision.transforms as transform
from torch.utils.tensorboard import SummaryWriter