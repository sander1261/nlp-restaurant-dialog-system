from parse_data import parse_data
from evaluation import evaluate

from collections import Counter
from tqdm import tqdm


def majority_baseline(test_X: list[list[int]], train_y: list[str])-> list[str]:
    """
    Perform majority class baseline.

    Finds the majority class in training labels and always predicts it.

    @param test_X (list[list[int]]): Input sentences 
        (only used for length).
    @param train_y (list[str]): labels for training data

    @return (list[str]): list of majority class for each datapoint.
    """
    counter = Counter(train_y)
    majority_class, count = counter.most_common(1)[0]
    print(
        f"majority class in training data: '{majority_class}' ({count} times)"
    )

    predictions = [majority_class] * len(test_X)

    return predictions

def rule_based_baseline(sentences: list[list[str]])-> list[str]:
    """
    Rule based system for the second baseline requested by assignment.
    
    The rules were established in the following way:
    - For each label in the data file, the frequency was counted.
    - The labels were ordered by frequency (descending).
    - For each label, the dataset was manually inspected on frequently
        occurring words.
    - These words were added to the rule based system.
    - For each added word, the accuracy was validated.
    - Once the minimal accuracy was achieved, the baseline was 
        considered finished.

    @param sentences: list[list[str]]: Sentences to perform baseline 
        prediction on.
    
    @return (list[str]): predictions.
    """
    predict_y = []
    for sentence in tqdm(sentences, desc="Predicting labels"):
        if "what" in sentence or \
            "whats" in sentence or \
            "address" in sentence or \
            ("phone" in sentence and "number" in sentence) \
            or "get" in sentence: 
            predict_y.append("request")
        elif "thank" in sentence:
            predict_y.append("thankyou")
        elif ("how" in sentence and "about" in sentence) or \
            "else" in sentence or \
            "other" in sentence:
            predict_y.append("reqalts")
        elif "cough" in sentence or \
            "unintelligible" in sentence or \
            "sil" in sentence:
            predict_y.append("null")
        elif "yes" in sentence or \
            "right" in sentence or \
            "yea" in sentence:
            predict_y.append("affirm")
        elif "no" in sentence:
            predict_y.append("negate")
        elif "goodbye" in sentence or \
            "bye" in sentence:
            predict_y.append("bye")
        else:
            predict_y.append("inform")

    return predict_y


if __name__ == "__main__":
    print(
        "You opted to run the baselines stand-alone. " \
        "This will run several evaluations and display their results."
    )
    print("----------------------------------------------")
    print("FIRST EXPERIMENTS USING DATA WITH DUPLICATION:")
    print("----------------------------------------------")
    train_X, test_X, train_y, test_y = parse_data(
        do_drop_duplicates=False, 
        do_bag_of_words=False
    )
    print("----------------------")
    print("Baseline 1:")
    predict_y = majority_baseline(test_X, train_y)
    evaluate(test_y, predict_y, do_conf_matrix=False)
    print("----------------------")
    print("Baseline 2:")
    predict_y = rule_based_baseline(test_X)
    evaluate(test_y, predict_y, do_conf_matrix=False)
    print("-----------------------------------------------")
    print("NOW EXPERIMENTS USING DATA WITHOUT DUPLICATION:")
    print("-----------------------------------------------")
    train_X, test_X, train_y, test_y = parse_data(
        do_drop_duplicates=True, 
        do_bag_of_words=False
    )
    print("----------------------")
    print("Baseline 1:")
    predict_y = majority_baseline(test_X, train_y)
    evaluate(test_y, predict_y, do_conf_matrix=False)
    print("----------------------")
    print("Baseline 2:")
    predict_y = rule_based_baseline(test_X)
    evaluate(test_y, predict_y, do_conf_matrix=False)
