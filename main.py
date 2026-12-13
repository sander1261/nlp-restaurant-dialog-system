from baselines import majority_baseline, rule_based_baseline
from decision_tree import train_tree
from evaluation import evaluate
from parse_data import parse_data, bag_of_words
from FFNN import FFNN, train_FFNN
from state_transitions import StateTransition
import config

import pandas as pd
import numpy as np



def assignment_1a()-> None:
    """
    Perform all requirements for assignment 1a.

    In order, this function will:
    - Prepare the dataset without removing duplicates
    - Perform and evaluate first and second baseline
    - Perform and evaluate decision tree and neural network
    - Prepare the dataset with the duplicates removed
    - Perform and evaluate first and second baseline
    - Perform and evaluate decision tree and neural network
    - Display the final results
    """
    print("----------------------------------------------")
    print("FIRST EXPERIMENTS USING DATA WITH DUPLICATION:")
    print("----------------------------------------------")
    train_X, test_X, train_y, test_y, _ = parse_data(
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
    train_X, test_X, _ = bag_of_words(train_X, test_X)
    print("----------------------")
    print("Decision Tree:")
    train_tree(
        train_X, 
        test_X, 
        train_y, 
        test_y, 
        True, 
        criterion="entropy", 
        max_depth=25
    )
    print("----------------------")
    print("Neural Network:")
    train_FFNN(
        train_X, 
        test_X, 
        train_y, 
        test_y, 
        10,
        True, 
    )

    print("-----------------------------------------------")
    print("NOW EXPERIMENTS USING DATA WITHOUT DUPLICATION:")
    print("-----------------------------------------------")
    train_X, test_X, train_y, test_y, _ = parse_data(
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
    train_X, test_X, _ = bag_of_words(train_X, test_X)
    print("----------------------")
    print("Decision Tree:")
    train_tree(
        train_X, 
        test_X, 
        train_y, 
        test_y, 
        True, 
        criterion="entropy", 
        max_depth=25
    )
    print("----------------------")
    print("Neural Network:")
    train_FFNN(
        train_X, 
        test_X, 
        train_y, 
        test_y, 
        10,
        True
    )

def assignment_1c()-> None:
    """
    
    """
    print(
        "\n\033[1;35mConfig provided:\033[0;35m"
        f"{"".join([f"\n\t{name} = {getattr(config, name)}" for 
            name in dir(config) if name.isupper()])}"
        "\033[0;37m\n"
    )

    train_X, test_X, train_y, test_y, set_of_words = parse_data(
        do_drop_duplicates=True, 
        do_bag_of_words=True
    )
    print("Training neural network...")
    model = train_FFNN(
        train_X, 
        test_X, 
        train_y, 
        test_y, 
        10,
        False
    )
    print("\n\033[1;32mInteractive mode (type 'exit' to quit)\033[0;37m\n")
    state_transition = StateTransition(FFNN(model, train_y), set_of_words, True)
    while True:
        user_input = input("\033[1;33mEnter an utterance: \033[0;37m")
        if user_input == "exit":
            print("Exiting interactive mode.")
            break
        status = state_transition.transition(user_input)
        if status == -1:
            break

def update_restautant_info()-> None:
    """
    Update restaurant_info.csv with food_quality, 
    crowdedness and length_of_stay

    if these columns do not exist yet, they are added.
    if they already exist, their values are overwritten.
    Each column is filled with random values.
    """
    df = pd.read_csv("restaurant_info.csv")
    food_quality_choices = ["good", "average", "bad"]
    crowdedness_choices = ["busy", "not busy"]
    length_of_stay_choices = ["short", "long"]
    df["food_quality"] = np.random.choice(food_quality_choices, len(df))
    df["crowdedness"] = np.random.choice(crowdedness_choices, len(df))
    df["length_of_stay"] = np.random.choice(length_of_stay_choices, len(df))
    
    df.to_csv("restaurant_info.csv", index=False)
    print(
        "restaurant_info.csv updated with new random values for food quality, "
        "crowdedness and length of stay!"
    )

    

def main()-> None:
    """
    This main function runs all assignments.
    Allows you to choose between assignments.
    """
    user_input = input(
        "\033[1;32mFinished!\033[0;32m\n"
        "Please choose from the following:\n - assignment 1a (type `1a`)\n"
        " - assignment 1c (type `1c`)\n - update restaurant info\n"
        " - stop (type `exit`)\n"
        "(If something else is typed, system will run assignment 1c)\n"
        ": \033[0;37m"
    ).lower()
    while user_input != "exit":
        if user_input == "1a":
            assignment_1a()
        elif user_input == "1c":
            assignment_1c()
        elif user_input == "update restaurant info":
            update_restautant_info()
        else:
            assignment_1c()
        user_input = input(
            "\033[1;32mFinished!\033[0;32m\n"
            "Please choose from the following:\n - assignment 1a (type `1a`)\n"
            " - assignment 1c (type `1c`)\n - update restaurant info\n"
            " - stop (type `exit`)\n"
            "(If something else is typed, system will run assignment 1c)\n"
            ": \033[0;37m"
        ).lower()


if __name__ == "__main__":
    main()
