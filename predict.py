import torch
import pandas as pd
from data.loader import load_data
from core.model import GCN
from inference.predictor import Predictor
from utils.visualization import plot_embeddings

# Hyperparameters (Must match train.py)
args = {
    'hidden': 16,
    'dropout': 0.5,
    'cuda': torch.cuda.is_available(),
    'model_path': 'gcn_model.pth'
}

def predict():
    device = torch.device("cuda" if args['cuda'] else "cpu")
    print(f"Using device: {device}")

    # 1. Load data
    adj, features, labels, _, _, idx_test = load_data()
    
    # 2. Initialize Model and Load Weights
    model = GCN(nfeat=features.shape[1],
                nhid=args['hidden'],
                nclass=labels.max().item() + 1,
                dropout=args['dropout']).to(device)
    
    if not torch.cuda.is_available():
        model.load_state_dict(torch.load(args['model_path'], map_location=torch.device('cpu')))
    else:
        model.load_state_dict(torch.load(args['model_path']))
    
    model.eval()
    print(f"Model loaded from {args['model_path']}")

    # 3. Full Graph Inference
    with torch.no_grad():
        output = model(features.to(device), adj.to(device))
        probs = torch.exp(output)
        predictions = torch.argmax(probs, dim=1)
        
        # Calculate Test Accuracy
        correct = predictions[idx_test].eq(labels[idx_test].to(device)).sum().item()
        acc = correct / len(idx_test)
        print(f"\nTest Accuracy with loaded model: {acc:.4f}")

    # 4. Save Predictions to CSV
    results = pd.DataFrame({
        'node_id': range(len(predictions)),
        'predicted_class': predictions.cpu().numpy(),
        'actual_class': labels.numpy(),
        'confidence': probs.max(dim=1)[0].cpu().numpy()
    })
    results.to_csv("cora_predictions.csv", index=False)
    print("All predictions saved to cora_predictions.csv")

    # 5. Visualize Final Embeddings
    print("Generating embedding visualization...")
    with torch.no_grad():
        embeddings = model(features.to(device), adj.to(device), return_embed=True)
        plot_embeddings(embeddings.cpu(), labels, filename="final_embeddings.png")
    print("Visualization saved as final_embeddings.png")

    # 6. Example: Single Node Prediction
    predictor = Predictor(model, features.to(device), adj.to(device))
    target_node = 0
    p_class, confidence = predictor.predict(target_node)
    print(f"\nExample - Node {target_node}:")
    print(f"  Predicted Class: {p_class}")
    print(f"  Confidence: {confidence:.4f}")

if __name__ == "__main__":
    predict()
