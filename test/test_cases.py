import sys
sys.path.append("./")

from baselines import majority_baseline, rule_based_baseline
from decision_tree import train_tree
from evaluation import evaluate
from parse_data import parse_data, bag_of_words
from FFNN import train_FFNN


train_X, test_X, train_y, test_y = parse_data(
        do_drop_duplicates=False, 
        do_bag_of_words=True,
        file_name="test_vague_labels.dat",
    )
# print("----------------------")
# print("Baseline 1:")
# predict_y = majority_baseline(test_X, train_y)
# evaluate(test_y, predict_y, do_conf_matrix=False)
# print("----------------------")
# print("Baseline 2:")
# predict_y = rule_based_baseline(test_X)
# evaluate(test_y, predict_y, do_conf_matrix=False)
# train_X, test_X = bag_of_words(train_X, test_X)
# print("----------------------")
# print("Decision Tree:")
# train_tree(
#         train_X, 
#         test_X, 
#         train_y, 
#         test_y, 
#         True, 
#         criterion="entropy", 
#         max_depth=25
#     )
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


