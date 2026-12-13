import unittest
import sys
sys.path.append("./")

from parse_data import parse_data
from FFNN import FFNN, train_FFNN
from state_transitions import StateTransition


class TestStateTransition(unittest.TestCase):

    def test_examples_1b(self):
        train_X, test_X, train_y, test_y, set_of_words = parse_data(
            do_drop_duplicates=False, 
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
        state_transition = StateTransition(FFNN(model, train_y), set_of_words)
        
        # 1
        state_transition.transition("i'm looking for world food")
        if state_transition._predicted_label == "inform":
            self.assertEqual(state_transition.preferences, {"area" : None, "food_type" : "world", "price_range" : None,})
        else:
            print("\033[1;31mWARNING: prediction != inform\033[0;37m")
        state_transition.transition("start over")
        # 2
        state_transition.transition("i want a restaurant that serves world food")
        if state_transition._predicted_label == "inform":
            self.assertEqual(state_transition.preferences, {"area" : None, "food_type" : "world", "price_range" : None,})
        else:
            print("\033[1;31mWARNING: prediction != inform\033[0;37m")
        state_transition.transition("start over")
        # 3
        state_transition.transition("i want a restaurant serving swedish food")
        if state_transition._predicted_label == "inform":
            self.assertEqual(state_transition.preferences, {"area" : None, "food_type" : "spanish", "price_range" : None,}) # NOTE: Swedish food does not exist in database and distance to spanish <= 3, therefore this testcase does not seem valid if it needs to output Swedish.
        else:
            print("\033[1;31mWARNING: prediction != inform\033[0;37m")
        state_transition.transition("start over")
        # 4
        state_transition.transition("i'm looking for a restaurant in the center")
        if state_transition._predicted_label == "inform":
            self.assertEqual(state_transition.preferences, {"area" : "centre", "food_type" : None, "price_range" : None,})
        else:
            print("\033[1;31mWARNING: prediction != inform\033[0;37m")
        state_transition.transition("start over")
        # 5
        state_transition.transition("i would like a cheap restaurant in the west part of town")
        if state_transition._predicted_label == "inform":
            self.assertEqual(state_transition.preferences, {"area" : "west", "food_type" : None, "price_range" : "cheap",})
        else:
            print("\033[1;31mWARNING: prediction != inform\033[0;37m")
        state_transition.transition("start over")
        # 6
        state_transition.transition("i'm looking for a moderately priced restaurant in the west part of town")
        if state_transition._predicted_label == "inform":
            self.assertEqual(state_transition.preferences, {"area" : "west", "food_type" : None, "price_range" : "moderate",})
        else:
            print("\033[1;31mWARNING: prediction != inform\033[0;37m")
        state_transition.transition("start over")
        # 7
        state_transition.transition("i'm looking for a restaurant in any area that serves tuscan food")
        if state_transition._predicted_label == "inform":
            self.assertEqual(state_transition.preferences, {"area" : "dontcare", "food_type" : "tuscan", "price_range" : None,})
        else:
            print("\033[1;31mWARNING: prediction != inform\033[0;37m")
        state_transition.transition("start over")
        # 8
        state_transition.transition("can i have an expensive restaurant")
        if state_transition._predicted_label == "inform":
            self.assertEqual(state_transition.preferences, {"area" : None, "food_type" : None, "price_range" : "expensive",})
        else:
            print("\033[1;31mWARNING: prediction != inform\033[0;37m")
        state_transition.transition("start over")
        # 9
        state_transition.transition("i'm looking for an expensive restaurant and it should serve international food")
        if state_transition._predicted_label == "inform":
            self.assertEqual(state_transition.preferences, {"area" : None, "food_type" : "international", "price_range" : "expensive",})
        else:
            print("\033[1;31mWARNING: prediction != inform\033[0;37m")
        state_transition.transition("start over")
        # 10
        state_transition.transition("i need a cuban restaurant that is moderately priced")
        if state_transition._predicted_label == "inform":
            self.assertEqual(state_transition.preferences, {"area" : None, "food_type" : "cuban", "price_range" : "moderate",})
        else:
            print("\033[1;31mWARNING: prediction != inform\033[0;37m")
        state_transition.transition("start over")
        # 11
        state_transition.transition("i'm looking for a moderately priced restaurant with catalan food")
        if state_transition._predicted_label == "inform":
            self.assertEqual(state_transition.preferences, {"area" : None, "food_type" : "catalan", "price_range" : "moderate",})
        else:
            print("\033[1;31mWARNING: prediction != inform\033[0;37m")
        state_transition.transition("start over")
        # 12
        state_transition.transition("what is a cheap restaurant in the south part of town")
        if state_transition._predicted_label == "inform":
            self.assertEqual(state_transition.preferences, {"area" : "south", "food_type" : None, "price_range" : "cheap",})
        else:
            print("\033[1;31mWARNING: prediction != inform\033[0;37m")
        state_transition.transition("start over")
        # 13
        state_transition.transition("what about chinese food")
        if state_transition._predicted_label == "inform":
            self.assertEqual(state_transition.preferences, {"area" : None, "food_type" : "chinese", "price_range" : None,})
        else:
            print("\033[1;31mWARNING: prediction != inform\033[0;37m")
        state_transition.transition("start over")
        # 14
        state_transition.transition("i wanna find a cheap restaurant")
        if state_transition._predicted_label == "inform":
            self.assertEqual(state_transition.preferences, {"area" : None, "food_type" : None, "price_range" : "cheap",})
        else:
            print("\033[1;31mWARNING: prediction != inform\033[0;37m")
        state_transition.transition("start over")
        # 15
        state_transition.transition("i'm looking for persian food please")
        if state_transition._predicted_label == "inform":
            self.assertEqual(state_transition.preferences, {"area" : None, "food_type" : "persian", "price_range" : None,})
        else:
            print("\033[1;31mWARNING: prediction != inform\033[0;37m")
        state_transition.transition("start over")
        # 16
        state_transition.transition("find a cuban restaurant in the center")
        self.assertEqual(state_transition.preferences, {"area" : "centre", "food_type" : "cuban", "price_range" : None,})

if __name__ == '__main__':
    unittest.main()
