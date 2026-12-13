from tqdm import tqdm
import unittest
import sys
sys.path.append("./")

from parse_data import parse_data
from FFNN import FFNN, train_FFNN
from state_transitions import StateTransition


class testGlobalStateTransitionDiagram(unittest.TestCase):

    def parse_all_dialogs(self):
        data = []
        session_dialogue = []

        with open("all_dialogs.txt", "r") as f:
            for line in f:
                line = line.strip()

                if not line:
                    continue

                # Session is separated by long line of dashes.
                if line.startswith("----"):
                    if session_dialogue:
                        data.append(session_dialogue)
                        session_dialogue = []
                    continue
                elif line.startswith("user:"):
                    user_text = line[len("user:"):].strip()
                elif line.startswith("speech act:"):
                    speech_act = line[len("speech act:"):].strip()
                    if speech_act.startswith("inform"):
                        results = speech_act.replace("inform", "").replace("pricerange", "price_range").replace("food=", "food_type=").strip("()").split(",")
                        result_dict = {}
                        for result in results:
                            key, value = result.split("=")
                            result_dict[key] = value
                        speech_act = result_dict
                    session_dialogue.append((user_text, speech_act))

            if session_dialogue:
                data.append(session_dialogue)
        return data

    def test_examples_1b(self):
        train_X, test_X, train_y, test_y, set_of_words = parse_data(
            do_drop_duplicates=False, 
            do_bag_of_words=True
        )
        data = self.parse_all_dialogs()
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
        state_transition = StateTransition(
            FFNN(model, train_y), 
            set_of_words, 
            verbose=False
        )
        
        scores = 0
        total = 0
        valid_keys = ["area", "food_type", "price_range"]
        for dialog in tqdm(data, desc="validating all data in training set."):
            for action, response in dialog:
                # print(f"\033[1;35m\tAction: {action}\n\t\tResponse: {response}\033[0;37m")
                state_transition.transition(action)
                if type(response) == dict:
                    # print(f"\033[0;35m\t\tActual: {state_transition.preferences}\033[0;37m")
                    for key, value in response.items():
                        if key in valid_keys:
                            total += 1
                            if state_transition.preferences[key] != value:
                                scores += 1
                            # self.assertEqual(state_transition.preferences[key], value)
            state_transition.transition("start over")
        print(f"\033[1;32m{scores} out of {total} inform labels were carried out correctly. That is {scores / total * 100:.2f}%.\033[0;37m")

if __name__ == '__main__':
    unittest.main()
