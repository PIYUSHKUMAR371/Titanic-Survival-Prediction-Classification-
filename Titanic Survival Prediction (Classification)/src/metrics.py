from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import classification_report


def evaluate_model(model_name, y_true, predictions):

    """
    Evaluate classification model performance.
    """

    print(f"\n{model_name} Evaluation")
    print("-" * 40)

    # Accuracy
    accuracy = accuracy_score(y_true, predictions)
    print("Accuracy:", accuracy)

    # Precision
    precision = precision_score(y_true, predictions)
    print("Precision:", precision)

    # Recall
    recall = recall_score(y_true, predictions)
    print("Recall:", recall)

    # F1 Score
    f1 = f1_score(y_true, predictions)
    print("F1 Score:", f1)

    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_true, predictions))