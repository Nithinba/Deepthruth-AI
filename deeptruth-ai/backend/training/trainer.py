"""
Training pipeline for DeepTruth AI models.
Handles transfer learning, fine-tuning, checkpointing, and evaluation.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import timm
from collections import defaultdict

class DeepfakeDataset(Dataset):
    """Dataset class for deepfake images."""
    
    def __init__(self, root_dir: str, transform=None, class_to_idx: dict = None):
        self.root_dir = root_dir
        self.transform = transform
        self.class_to_idx = class_to_idx or {"real": 0, "fake": 1}
        self.images = []
        self.labels = []
        
        if os.path.exists(root_dir):
            for class_name in class_to_idx.keys():
                class_dir = os.path.join(root_dir, class_name)
                if os.path.isdir(class_dir):
                    for img_name in os.listdir(class_dir):
                        if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                            self.images.append(os.path.join(class_dir, img_name))
                            self.labels.append(self.class_to_idx[class_name])
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if self.transform:
            image = self.transform(image=image)["image"]
        
        return image, self.labels[idx]


class TrainingEngine:
    def __init__(
        self,
        model: nn.Module,
        train_dir: str,
        val_dir: str,
        device: str = "cpu",
        batch_size: int = 32,
        learning_rate: float = 1e-4,
        num_epochs: int = 20,
        experiment_name: str = "deepfake_detector"
    ):
        self.model = model.to(device)
        self.device = device
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.experiment_name = experiment_name
        
        # Setup data
        self.data_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        train_dataset = DeepfakeDataset(train_dir, transform=self.data_transform)
        val_dataset = DeepfakeDataset(val_dir, transform=self.data_transform)
        
        self.train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
        self.val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
        
        # Setup optimizer and loss
        self.criterion = nn.CrossEntropyLoss()
        # Handle class weighting if imbalanced
        self.optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=1e-2)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='max', patience=3, factor=0.5)
        
        # Tracking
        self.best_accuracy = 0.0
        self.history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
        self.best_model_path = f"checkpoints/{experiment_name}_best.pt"
        os.makedirs("checkpoints", exist_ok=True)
    
    def train_epoch(self):
        self.model.train()
        running_loss = 0.0
        running_corrects = 0
        
        pbar = tqdm(self.train_loader, desc="Training")
        for inputs, labels in pbar:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
            
            pbar.set_postfix({
                "loss": running_loss / ((pbar.n) * inputs.size(0)),
                "acc": running_corrects.double() / ((pbar.n + 1) * inputs.size(0)) * 100
            })
        
        epoch_loss = running_loss / len(self.train_loader.dataset)
        epoch_acc = running_corrects.double() / len(self.train_loader.dataset) * 100
        return epoch_loss, epoch_acc
    
    def validate_epoch(self):
        self.model.eval()
        running_loss = 0.0
        running_corrects = 0
        all_labels = []
        all_preds = []
        all_probs = []
        
        pbar = tqdm(self.val_loader, desc="Validation")
        with torch.no_grad():
            for inputs, labels in pbar:
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(inputs)
                probs = torch.softmax(outputs, dim=1)
                _, preds = torch.max(outputs, 1)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        epoch_loss = running_loss / len(self.val_loader.dataset)
        epoch_acc = running_corrects.double() / len(self.val_loader.dataset) * 100
        
        # Compute metrics
        try:
            roc_auc = roc_auc_score(all_labels, all_probs[:, 1])
        except:
            roc_auc = 0.0
        
        report = classification_report(all_labels, all_preds, target_names=["real", "fake"], output_dict=True)
        confusion = confusion_matrix(all_labels, all_preds)
        
        self.history["val_loss"].append(epoch_loss)
        self.history["val_acc"].append(epoch_acc)
        
        return epoch_loss, epoch_acc, roc_auc, report, confusion
    
    def train(self):
        print(f"Starting training: {self.experiment_name}")
        print(f"Device: {self.device}, Epochs: {self.num_epochs}, Batch size: {self.batch_size}")
        
        for epoch in range(1, self.num_epochs + 1):
            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc, val_roc_auc, val_report, val_confusion = self.validate_epoch()
            
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            
            # Update learning rate scheduler
            self.scheduler.step(val_acc)
            
            # Save best model
            if val_acc > self.best_accuracy:
                self.best_accuracy = val_acc
                torch.save(self.model.state_dict(), self.best_model_path)
                print(f"Epoch {epoch}: Saved best model with val accuracy {val_acc:.2f}%")
            
            print(f"Epoch {epoch}/{self.num_epochs} | "
                  f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
                  f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}% | "
                  f"Val ROC-AUC: {val_roc_auc:.4f}")
        
        # Load best model
        self.model.load_state_dict(torch.load(self.best_model_path, map_location=self.device))
        print(f"Training complete. Best val accuracy: {self.best_accuracy:.2f}%")
        print(f"Best model loaded from: {self.best_model_path}")
        
        return self.history
    
    def plot_training_history(self, save_path: str = "reports/training_history.png"):
        import matplotlib.pyplot as plt
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Loss plot
        ax1.plot(self.history["train_loss"], label="Train Loss")
        ax1.plot(self.history["val_loss"], label="Val Loss")
        ax1.set_title("Training and Validation Loss")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.legend()
        
        # Accuracy plot
        ax2.plot(self.history["train_acc"], label="Train Acc")
        ax2.plot(self.history["val_acc"], label="Val Acc")
        ax2.set_title("Training and Validation Accuracy")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Accuracy (%)")
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
        print(f"Training history saved to: {save_path}")


if __name__ == "__main__":
    # Example usage
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Create model
    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=2)
    
    # Initialize trainer
    trainer = TrainingEngine(
        model=model,
        train_dir="datasets/train",
        val_dir="datasets/val",
        device=device,
        batch_size=32,
        learning_rate=1e-4,
        num_epochs=10,
        experiment_name="effnet_b0_baseline"
    )
    
    # Train
    history = trainer.train()
    
    # Plot results
    trainer.plot_training_history()
    
    # Print classification report from last val
    print("\nFinal validation report:")
    print(trainer.history.get("last_report", "Not stored"))
