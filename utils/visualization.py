import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import torch
import matplotlib
matplotlib.use('Agg') # Non-interactive backend

def plot_embeddings(embeddings, labels, filename="embeddings.png", title="GCN Node Embeddings"):
    """
    Visualizes node embeddings using t-SNE and saves to a file.
    """
    print(f"Computing t-SNE and saving to {filename}...")
    embeddings = embeddings.detach().cpu().numpy()
    labels = labels.cpu().numpy()
    
    tsne = TSNE(n_components=2, random_state=42)
    embeds_2d = tsne.fit_transform(embeddings)
    
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(embeds_2d[:, 0], embeds_2d[:, 1], c=labels, cmap='jet', alpha=0.7)
    plt.colorbar(scatter)
    plt.title(title)
    plt.savefig(filename)
    plt.close()
    print(f"Embedding plot saved as {filename}")

def plot_loss(train_losses, val_losses, filename="loss_curve.png"):
    """
    Plots training and validation loss and saves to a file.
    """
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training and Validation Loss')
    plt.savefig(filename)
    plt.close()
    print(f"Loss curve saved as {filename}")
