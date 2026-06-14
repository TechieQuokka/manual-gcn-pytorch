import torch

def accuracy(output, labels):
    """
    Computes accuracy of predictions.
    """
    preds = output.max(1)[1].type_as(labels)
    correct = preds.eq(labels).double()
    correct = correct.sum()
    return correct / len(labels)

def classification_report(output, labels):
    # Basic metric summary placeholder
    # In a full research project, you might use sklearn's classification_report
    pass
