# INFOMAIR Lab Assignment

## Group B4

> Sander Wernet, Co-Author A, Co-Author B & Co-Author C

---

## Running experiments
To run the experiments, simply execute experiment.py:
```
python experiment.py
```

The logs of the user interactions will be placed in `output_logs/`. Each log file follows the following format:
```
log_{name of your device}_{participant ID}_{date}_{time}.txt
```

The results of the questionairs will be saved to a csv file with the following format:
```
log_{name of your device}.csv
```

## Installation Instructions

1. Install the requirements.txt
   - Python version used: 3.13.5
   - `pip install -r requirements.txt`
2. Configure settings
   - Configure which restrictions/alterations you want on the model by changing them in config.py
3. Run main.py
   - `python main.py`
   - Navigate the terminal menu to select the function you want to run.

<!--  Dit willen ze niet weten.

## Assignment 1a results
- Only accuracy on test set is reported here, for other statistics, run the code.

|Duplicated data|Model|Accuracy|
|:-------------:|-----|:------:|
|yes|majority baseline| 40.042%|
|yes|rule-based baseline| 89.728%|
|yes|Decision tree (max depth 25)| 96.341%|
|yes|FFNN (10 epochs)| 98.719%|
|no|majority baseline| 55.597%|
|no|rule-based baseline| 81.468%|
|no|Decision tree (max depth 25)| 87.065%|
|no|FFNN (10 epochs)| 92.786%|
-->

- **NOTE:** depending on your terminal of choice, the ANSII colours might not work. We therefore recommend using Visual Studio Code, as we have verified our system using it.

## Express example usage

- **NOTE:** Removing punctuation was not part of the assignment, we therefore recommend not using any to validate the system with.

### 1. Default configuration

This configuration is the default as provided by the assignment.

**Config:**

```py
USE_ALL_CAPS = False
USE_SYSTEM_OUTPUT_DELAY = False
TEXT_TO_SPEECH_OUTPUT = False
USE_SECOND_BASELINE_INSTEAD = False
```

**Conversation:**

```md
> User selects to run assignment 1c
> System: Hello, welcome to the Cambridge restaurant system? You can ask for restaurants by area, price range or food type. How may I help you?
> Enter an utterance: i would like to eat portuguese food
> System: What part of town do you have in mind?
> Enter an utterance: in the south part of town please
> System: Would you like something in the cheap, moderate, or expensive price range?
> Enter an utterance: i would like a cheap restaurant
> System: Did you say you are looking for a restaurant in the south of town?
> Enter an utterance: yes
> System: Do you have any other preferences? If so, please provide them
> Enter an utterance: No i think i am good
> System: nandos is a nice place in the south of town serving tasty portuguese food, and the prices are cheap.
> Enter an utterance: thank you
> System: Enjoy your dinner.
```

---

### 2. Output in ALL CAPS

This configuration changes the system output to always be upper case.

**Config:**

```py
USE_ALL_CAPS = True
USE_SYSTEM_OUTPUT_DELAY = False
TEXT_TO_SPEECH_OUTPUT = False
USE_SECOND_BASELINE_INSTEAD = False
```

**Conversation:**

```md
> User selects to run assignment 1c
> System: HELLO, WELCOME TO THE CAMBRIDGE RESTAURANT SYSTEM? YOU CAN ASK FOR RESTAURANTS BY AREA, PRICE RANGE OR FOOD TYPE. HOW MAY I HELP YOU?
> Enter an utterance: i would like to eat portuguese food
> System: WHAT PART OF TOWN DO YOU HAVE IN MIND?
> Enter an utterance: in the south part of town please
> System: WOULD YOU LIKE SOMETHING IN THE CHEAP, MODERATE, OR EXPENSIVE PRICE RANGE?
> Enter an utterance: i would like a cheap restaurant
> System: DID YOU SAY YOU ARE LOOKING FOR A RESTAURANT IN THE SOUTH OF TOWN?
> Enter an utterance: yes
> System: DO YOU HAVE ANY OTHER PREFERENCES? IF SO, PLEASE PROVIDE THEM
> Enter an utterance: No i think i am good
> System: NANDOS IS A NICE PLACE IN THE SOUTH OF TOWN SERVING TASTY PORTUGUESE FOOD, AND THE PRICES ARE CHEAP.
> Enter an utterance: thank you
> System: ENJOY YOUR DINNER.
```

---

### 3. use a 3 second system output delay

This configuration changes the system to always wait 3 seconds before providing an output.

**Config:**

```py
USE_ALL_CAPS = False
USE_SYSTEM_OUTPUT_DELAY = True
TEXT_TO_SPEECH_OUTPUT = False
USE_SECOND_BASELINE_INSTEAD = False
```

**Conversation:**

```md
> User selects to run assignment 1c
> System: Hello, welcome to the Cambridge restaurant system? You can ask for restaurants by area, price range or food type. How may I help you?
> Enter an utterance: i would like to eat portuguese food
> _system waits 3 seconds_
> System: What part of town do you have in mind?
> Enter an utterance: in the south part of town please
> _system waits 3 seconds_
> System: Would you like something in the cheap, moderate, or expensive price range?
> Enter an utterance: i would like a cheap restaurant
> _system waits 3 seconds_
> System: Did you say you are looking for a restaurant in the south of town?
> Enter an utterance: yes
> _system waits 3 seconds_
> System: Do you have any other preferences? If so, please provide them
> Enter an utterance: No i think i am good
> _system waits 3 seconds_
> System: nandos is a nice place in the south of town serving tasty portuguese food, and the prices are cheap.
> Enter an utterance: thank you
> _system waits 3 seconds_
> System: Enjoy your dinner.
```

---

### 4. Text to speech output

This configuration replaces the text output in the commandline interface with a text to speech model. Be sure to turn on your system volume.

**Config:**

```py
USE_ALL_CAPS = False
USE_SYSTEM_OUTPUT_DELAY = False
TEXT_TO_SPEECH_OUTPUT = True
USE_SECOND_BASELINE_INSTEAD = False
```

**Conversation:**

```md
> User selects to run assignment 1c
> _System speaks:_ Hello, welcome to the Cambridge restaurant system? You can ask for restaurants by area, price range or food type. How may I help you?
> Enter an utterance: i would like to eat portuguese food
> _System speaks:_ What part of town do you have in mind?
> Enter an utterance: in the south part of town please
> _System speaks:_ Would you like something in the cheap, moderate, or expensive price range?
> Enter an utterance: i would like a cheap restaurant
> _System speaks:_ Did you say you are looking for a restaurant in the south of town?
> Enter an utterance: yes
> _System speaks:_ Do you have any other preferences? If so, please provide them
> Enter an utterance: No i think i am good
> _System speaks:_ nandos is a nice place in the south of town serving tasty portuguese food, and the prices are cheap.
> Enter an utterance: thank you
> _System speaks:_ Enjoy your dinner.
```

### 5. Replacing the neural network with the rule-based baseline

This configuration replaces the neural network with the rule-based baseline instead.

- **Note:** In the example conversation provided, the model works just as well as the neural network, hence the lack of changes.

**Config:**

```py
USE_ALL_CAPS = False
USE_SYSTEM_OUTPUT_DELAY = False
TEXT_TO_SPEECH_OUTPUT = False
USE_SECOND_BASELINE_INSTEAD = True
```

**Conversation:**

```md
> User selects to run assignment 1c
> System: Hello, welcome to the Cambridge restaurant system? You can ask for restaurants by area, price range or food type. How may I help you?
> Enter an utterance: i would like to eat portuguese food
> System: What part of town do you have in mind?
> Enter an utterance: in the south part of town please
> System: Would you like something in the cheap, moderate, or expensive price range?
> Enter an utterance: i would like a cheap restaurant
> System: Did you say you are looking for a restaurant in the south of town?
> Enter an utterance: yes
> System: Do you have any other preferences? If so, please provide them
> Enter an utterance: No i think i am good
> System: nandos is a nice place in the south of town serving tasty portuguese food, and the prices are cheap.
> Enter an utterance: thank you
> System: Enjoy your dinner.
```

## File by file description

(python files only)

- FFNN.py
  - Contains implementation for a feed forward neural network. The `train_FFNN()` method can be used to construct, train, and evaluate a neural network, provided it gets a valid dataset input.
  - When the file is run stand alone, it will run some example networks, but it should be run via main.py
- Baselines.py
  - Contains the majority rule baseline in the `majority_baseline()` method. This method finds the most frequently occurring label in the training data and always predicts this label for each test input.
  - Contains the rule-based baseline in the `rule_based_baseline()` method. This method contains a decision tree that was hand-crafted by us. More details can be found in the method docstring.
  - This file can not be run standalone. Run main.py instead.
- config.py
  - Contains 4 settings for configuration in accordance with assignment 1c. By default voice narration is turned on.
- decision_tree.py
  - Contains implementation for a decision tree. The `train_tree()` method can be used to construct, train, and evaluate a decision tree, provided it gets a valid dataset input.
  - When the file is run stand alone, it will run some example trees, but it should be run via main.py
- evaluation.py
  - Contains a single method (`evaluate()`) that can validate any model based on a set of prediction and ground truth labels.
  - This file can not be run standalone. Run main.py instead.
- main.py
  - Contains the method `assignment_1a()` that runs all the requirements for assignment 1a.
  - Contains the `main()` method that currently calls `assignment_1a()` and exists. If altered it can also run a manual dialog where a user can talk to the majority baseline.
- parse_data.py
  - This file contains all the methods required for the parsing of the data.
  - We recommend reading the docstrings in the file to get an overview of their functionality, as they are rudimentary and easy to follow.
- state_transitions.py
  - This file contains all the code for the state transition diagram and its workings.
  - We recommend reading the docstrings in the file to get an overview of the full functionality, as there are many functions, all be they easy to understand.
- test/ directory
  - This directory contains the 16 testcases provided by the assignment. You can run them by running test_state_transition.py using `python test_state_transition.py`

## State transition diagram

![state_transition_diagram.png](state_transition_diagram.png)

## Disclaimers

> To create this codebase we primarily used prior knowledge and package documentation (integrated into the IDE). Any and all code gotten via different means are clearly documented as such and are accompanied by a source.
