import torch
import os
from data.loader import load_data
from core.model import GCN
from training.trainer import GCNTrainer
from utils.visualization import plot_loss

# Hyperparameters
args = {
    'seed': 42,
    'epochs': 200,
    'lr': 0.01,
    'weight_decay': 5e-4,
    'hidden': 16,
    'dropout': 0.5,
    'cuda': torch.cuda.is_available(),
    'model_path': 'gcn_model.pth'
}

def train():
    device = torch.device("cuda" if args['cuda'] else "cpu")
    print(f"Using device: {device}")
    
    torch.manual_seed(args['seed'])
    if args['cuda']:
        torch.cuda.manual_seed(args['seed'])

    # 1. Load data
    try:
        adj, features, labels, idx_train, idx_val, _ = load_data()
    except FileNotFoundError:
        print("Error: Cora dataset files not found. Run the download script first.")
        return

    # Move data to device
    adj = adj.to(device)
    features = features.to(device)
    labels = labels.to(device)
    idx_train = idx_train.to(device)
    idx_val = idx_val.to(device)

    # 2. Initialize Model
    model = GCN(nfeat=features.shape[1],
                nhid=args['hidden'],
                nclass=labels.max().item() + 1,
                dropout=args['dropout']).to(device)
    
    trainer = GCNTrainer(model, lr=args['lr'], weight_decay=args['weight_decay'])

    # 3. Training Loop
    print("Starting training...")
    val_losses = []
    
    for epoch in range(args['epochs']):
        loss_val = trainer.train_epoch(epoch, features, adj, labels, idx_train, idx_val)
        val_losses.append(loss_val)

    # 4. Save Model
    torch.save(model.state_dict(), args['model_path'])
    print(f"\nTraining Finished! Model saved to {args['model_path']}")

    # 5. Save Training Curve
    plot_loss(range(len(val_losses)), val_losses, filename="training_loss.png")
    print("Loss curve saved as training_loss.png")

if __name__ == "__main__":
    train()
