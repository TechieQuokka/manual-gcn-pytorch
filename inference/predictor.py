import torch

class Predictor:
    """
    Interface for making predictions on new or existing nodes.
    """
    def __init__(self, model, features, adj):
        self.model = model
        self.features = features
        self.adj = adj
        self.model.eval()

    def predict(self, node_idx):
        with torch.no_grad():
            output = self.model(self.features, self.adj)
            # Convert log_softmax to probabilities
            probs = torch.exp(output[node_idx])
            pred_class = torch.argmax(probs).item()
            confidence = probs[pred_class].item()
        return pred_class, confidence

    def get_top_k(self, node_idx, k=3):
        with torch.no_grad():
            output = self.model(self.features, self.adj)
            probs = torch.exp(output[node_idx])
            top_probs, top_classes = torch.topk(probs, k)
        return top_classes.tolist(), top_probs.tolist()
