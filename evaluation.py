from sklearn.metrics import \
    accuracy_score, \
    classification_report, \
    ConfusionMatrixDisplay, \
    confusion_matrix, \
    f1_score, \
    precision_score, \
    recall_score
import matplotlib.pyplot as plt
import numpy as np


def evaluate(
    test_y: list[str], 
    predict_y: list[str], 
    do_conf_matrix: bool=False
)-> None:
    """
    Eveluation method for any model.

    Compares the test labels and prediction labels to calculate:
    - accuracy
    - precision
    - recall
    - confusion matrix (shows the plot)

    @param test_y (list[str]): Labels for test dataset.
    @param predict_y (list[str]): Labels for prediction, 
        corresponding to test_y by index.
    @param do_conf_matrix (bool): 
        Show the confusion matrix if True. (DEFAULT=True)
    """
    accuracy = accuracy_score(test_y, predict_y)
    precision = precision_score(
        test_y, 
        predict_y, 
        average="weighted", 
        zero_division=np.nan
    )
    recall = recall_score(
        test_y, 
        predict_y, 
        average="weighted", 
        zero_division=np.nan
    )
    micro_f1 = f1_score(
        test_y, 
        predict_y, 
        average="micro", 
        zero_division=np.nan
    )
    macro_f1 = f1_score(
        test_y, 
        predict_y, 
        average="macro", 
        zero_division=np.nan
    )
    print(
        "Performance:\n"
        f"\tAccuracy: {accuracy*100:.3f}%\n"
        f"\tPrecision: {precision*100:.3f}%\n"
        f"\tRecall: {recall*100:.3f}%\n"
        f"\tMicro F1: {micro_f1*100:.3f}%\n"
        f"\tMacro F1: {macro_f1*100:.3f}%\n"
    )

    # Printing the results separated by class.
    print(
        classification_report(
            test_y, 
            predict_y, 
            digits=3, 
            zero_division=np.nan
        )
    )

    if do_conf_matrix:
        conf_matrix = confusion_matrix(test_y, predict_y)
        conf_matrix_display = ConfusionMatrixDisplay(
            confusion_matrix=conf_matrix, 
            # If a label is not in training data or predictions, 
            # the confusion matrix will have issues, 
            # hence this condition.
            display_labels=[ label for label in [
                "ack", 
                "affirm", 
                "bye", 
                "confirm", 
                "deny", 
                "hello", 
                "inform", 
                "negate", 
                "null", 
                "repeat", 
                "reqalts", 
                "reqmore", 
                "request", 
                "restart", 
                "thankyou"
            ] if label in set(test_y) or label in set(predict_y)] 
        )
        conf_matrix_display.plot()
        plt.xticks(rotation=90)
        plt.savefig("conf_matrix.png")
        plt.show()
