import config
from parse_data import parse_data, bag_of_words
from FFNN import FFNN, train_FFNN
from state_transitions import StateTransition

import os
import socket
from datetime import datetime


QUESTIONS = [
    ("annoying", "enjoyable"),
    ("not understandable", "understandable"),
    ("creative", "dull"),
    ("easy to learn", "difficult to learn"),
    ("valuable", "inferior"),
    ("boring", "exciting"),
    ("not interesting", "interesting"),
    ("unpredictable", "predictable"),
    ("fast", "slow"),
    ("inventive", "conventional"),
    ("obstructive", "supportive"),
    ("good", "bad"),
    ("complicated", "easy"),
    ("unlikable", "pleasing"),
    ("usual", "leading edge"),
    ("unpleasant", "pleasant"),
    ("secure", "not secure"),
    ("motivating", "demotivating"),
    ("meets expectations", "does not meet expectations"),
    ("inefficient", "efficient"),
    ("clear", "confusing"),
    ("impractical", "practical"),
    ("organized", "cluttered"),
    ("attractive", "unattractive"),
    ("friendly", "unfriendly"),
    ("conservative", "inovative"),
]

device_name = socket.gethostname()
if len(os.listdir("output_logs")) > 1:
    usr_id = int(os.listdir("output_logs")[-1].split("_")[2]) + 1
else:
    usr_id = 0
log_filename = f"output_logs/log_{device_name}_{usr_id}_{datetime.now().strftime("%d-%m-%Y__%H-%M-%S")}.txt"
results_filename = f"experiment_results_{device_name}.csv"
if os.path.exists(results_filename):
    results_file = open(results_filename, "a")
else:
    results_file = open(results_filename, "a")
    results_file.write(f"User_ID,Trial_number,User_gender,User_age,{','.join([(l + "-" + r).replace(" ", "_") for l, r in QUESTIONS])}\n")
usr_gender, usr_age = None, None

def experiment()-> None:
    """
    This experiment function runs all experiments.
    Allows you to choose the group of the participant.
    """
    print("reading / loading data...")
    train_X, test_X, train_y, test_y, set_of_words = parse_data(
        do_drop_duplicates=True, 
        do_bag_of_words=True
    )
    print("Training / loading neural network...")
    model = train_FFNN(
        train_X, 
        test_X, 
        train_y, 
        test_y, 
        10,
        False,
        use_cache=True
    )

    user_input = input(
"""
Please select the group of the particiant:\n
    - Group A (type `A`) will first do TTS, then no TTS.\n
    - Group B (type `B`) will first do no TTS, then TTs.\n
    - If something else is typed, participant will be assigned to group B.
"""
    ).lower()
    os.system('cls' if os.name == 'nt' else 'clear')

    print("""
    \033[1;35mWelcome!
    \033[0;35mYou are going to be testing our restaurant recommendation system. Once you are ready, you will first proceed with two practice
    trials, followed by two experiment trials. In each trial, the system will interact with you through speech or text. 
    The goal of each trial is to find a suitable restaurant to have dinner. You receive instructions, for example: "Find a cheap
    restaurant that serves italian food. Also make sure to get the phone number and adress of the place." Then you can just play 
    around with the system, to see if you manage to complete your task. There are no wrong answers. You will just be an end-user
    testing our system.
    In between, and after the trials there will also be an \033[1;36mquestionaire\033[0;35m which we ask you to fill out.\033[0;37m
    """)
    global usr_gender
    global usr_age
    usr_gender, usr_age = ask_gender_age()

    config.TEXT_TO_SPEECH_OUTPUT = user_input == "a"

    first_practice(model, train_y, set_of_words)
    first_experiment(model, train_y, set_of_words)
    run_survey(trial_number=3)

    config.TEXT_TO_SPEECH_OUTPUT = not user_input == "a"

    second_practice(model, train_y, set_of_words)
    second_experiment(model, train_y, set_of_words)
    run_survey(trial_number=4)

    print(
        "\033[1;35m\n\tAll trials have now been concluded.\n"
        "\tThank you very much for participating!\033[0;37m"
    )

def first_practice(model, train_y, set_of_words)-> None:
    """
    Run trial 1 of the experiment.
    """
    print(
        "\033[1;35m\n    Task 1:\n\033[0;35m"
        "\033[3;35m\tNote: This task is a practice task to get yourself familiar with the experiment. "
        "You are allowed to experiment and make mistakes.\n"
        "\033[1;35m\tYou want to find an expensive restaurant and it should be in the south part of town.\n"
        "\tYou want to know the phone number and address of the venue.\n"
        "\tWhen you're finished, type `exit`.\n\033[0;37m"
    )

    state_transition = StateTransition(FFNN(model, train_y), set_of_words, False, True, log_filename)
    user_input = ""
    while user_input != "exit":
        user_input = input("\033[1;33mEnter an utterance: \033[0;37m")
        if user_input == "exit":
            print("Exiting interactive mode.")
            break
        status = state_transition.transition(user_input)
        if status == -1:
            break

def second_practice(model, train_y, set_of_words)-> None:
    """
    Run trial 2 of the experiment.
    """
    print(
        "\033[1;35m\n    Task 2:\n\033[0;35m"
        "\033[3;35m\tNote: This task is a practice task to get yourself familiar with the experiment. "
        "You are allowed to experiment and make mistakes.\n"
        "\033[1;35m\tYou want to find a moderately priced restaurant and it should be in the east part of town.\n"
        "\tAfter you have gotten a recommendation you should ask what type of food the venue serves.\n"
        "\tWhen you're finished, type `exit`.\n\033[0;37m"
    )

    state_transition = StateTransition(FFNN(model, train_y), set_of_words, False, True, log_filename)
    user_input = ""
    while user_input != "exit":
        user_input = input("\033[1;33mEnter an utterance: \033[0;37m")
        if user_input == "exit":
            print("Exiting interactive mode.")
            break
        status = state_transition.transition(user_input)
        if status == -1:
            break


def first_experiment(model, train_y, set_of_words)-> None:
    """
    Run trial 3 of the experiment.
    """
    print(
        "\033[1;35m\n    Task 3:\n\033[0;35m"
        "\033[3;35m\tNote: This trial will conclude with a short survey.\n"
        "\033[1;35m\tYou want to find an expensively priced restaurant and it should serve Cuban food.\n"
        "\tIf there is no such venue, ask for a place with British food. Make sure you get the phone number.\n"
        "\tWhen you're finished, type `exit`.\n\033[0;37m"
    )

    state_transition = StateTransition(FFNN(model, train_y), set_of_words, False, True, log_filename)
    user_input = ""
    while user_input != "exit":
        user_input = input("\033[1;33mEnter an utterance: \033[0;37m")
        if user_input == "exit":
            print("Exiting interactive mode.")
            break
        status = state_transition.transition(user_input)
        if status == -1:
            break


def second_experiment(model, train_y, set_of_words)-> None:
    """
    Run trial 4 of the experiment.
    """
    print(
        "\033[1;35m\n    Task 4:\n\033[0;35m"
        "\033[3;35m\tNote: This trial will conclude with a short survey.\n"
        "\033[1;35m\tYou want to find a restaurant in the centre of town and it should serve seafood.\n"
        "\tMake sure to ask for another suggestion. Make sure you get the address and phone number of this second suggestion.\n"
        "\tWhen you're finished, type `exit`.\n\033[0;37m"
    )

    state_transition = StateTransition(FFNN(model, train_y), set_of_words, False, True, log_filename)
    user_input = ""
    while user_input != "exit":
        user_input = input("\033[1;33mEnter an utterance: \033[0;37m")
        if user_input == "exit":
            print("Exiting interactive mode.")
            break
        status = state_transition.transition(user_input)
        if status == -1:
            break

def ask_gender_age()-> tuple[str, str]:
    gender = input("\033[1;36mPlease enter your gender: \033[0;37m")
    age = input("\033[1;36mPlease enter your age: \033[0;37m")
    return gender, age

def run_survey(trial_number: int):
    print() # blank line
    results = []
    for i, question in enumerate(QUESTIONS):
        formatted_question = f"\033[1;36mQuestion {i+1}/{len(QUESTIONS)}: Please assess the product now by writing the number\n{" " * len(question[0])}  1  2  3  4  5  6  7 \n{question[0]}  o  o  o  o  o  o  o  {question[1]}\n\033[0;37m"
        answer = input(formatted_question)
        while answer.lower() not in ["1", "2", "3", "4", "5", "6", "7"]:
            print("---Input not recognised, try again---")
            answer = input(formatted_question)
        results.append(answer)
    results_file.write(f"{usr_id},{trial_number},{usr_gender},{usr_age},{','.join(results)}\n")

# TODO: joris: ffe instructie readme voor experimenten uitvoeren

if __name__ == "__main__":
    experiment()
    results_file.close()
