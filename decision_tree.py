from parse_data import parse_data
from evaluation import evaluate

from sklearn.tree import DecisionTreeClassifier


RANDOM_STATE = 42 # for tree

def train_tree(
    train_X: list[list[int]],
    test_X: list[list[int]],
    train_y: list[str],
    test_y: list[str],
    do_evaluation: bool=True,
    **kwargs: dict
)-> DecisionTreeClassifier:
    """
    Train decision tree.

    Test data only used if do_evaluation

    @param train_X (list[list[int]]): Training input as bag of words.
    @param test_X (list[list[int]]): Test input as bag of words.
    @param train_y (list[str]): Training labels as strings.
    @param test_y (list[str]): Test labels as strings.
    @param do_evaluation (bool): Perform evaluation if True.
        (DEFAULT: True)
    @param (dict): Kwargs to pass straight to the tree.

    @return (DecisionTreeClassifier) Trained tree.
    """
    tree = DecisionTreeClassifier(random_state=RANDOM_STATE, **kwargs)
    tree.fit(train_X, train_y)
    if do_evaluation:
        predict_y = tree.predict(test_X)
        evaluate(predict_y, test_y)
    return tree


if __name__ == "__main__":
    print(
        "You opted to run the decision_tree file stand-alone. " 
        "This will run several trees and display their results."
    )
    print("----------------------------------------------")
    print("FIRST EXPERIMENTS USING DATA WITH DUPLICATION:")
    print("----------------------------------------------")
    train_X, test_X, train_y, test_y = parse_data(do_drop_duplicates=False)
    print("----------------------")
    print("Tree with depth of 10:")
    train_tree(
        train_X, 
        test_X, 
        train_y, 
        test_y, 
        True, 
        criterion="entropy", 
        max_depth=10
    )
    print("----------------------")
    print("Tree with depth of 25:")
    train_tree(
        train_X, 
        test_X, 
        train_y, 
        test_y, 
        True, 
        criterion="entropy", 
        max_depth=25
    )
    print("-----------------------------------------------")
    print("NOW EXPERIMENTS USING DATA WITHOUT DUPLICATION:")
    print("-----------------------------------------------")
    train_X, test_X, train_y, test_y = parse_data(do_drop_duplicates=True)
    print("----------------------")
    print("Tree with depth of 10:")
    train_tree(
        train_X, 
        test_X, 
        train_y, 
        test_y, 
        True, 
        criterion="entropy", 
        max_depth=10
    )
    print("----------------------")
    print("Tree with depth of 25:")
    train_tree(
        train_X, 
        test_X, 
        train_y, 
        test_y, 
        True, 
        criterion="entropy", 
        max_depth=25
    )
