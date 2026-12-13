import config as config
import parse_data as parse_data
from baselines import rule_based_baseline
from keywords import KEYWORDS

import pandas as pd
import Levenshtein
import random
import re
import time
import pyttsx3 as tts
from typing import Any


class StateTransition:
    """
    Class for state transition machine.

    Class implements a state transition diagram and lets user input
    traverse the graph via model predictions.

    # Public methods
    @method transition(user_input): 
        Transition function to move through states.

    # Public parameters
    @param df_restaurant (pd.DataFrame): 
        Contents of restaurant_info.csv, as pandas DataFrame object.
    @param model (Any): model with predict function that returns string.
    @param set_of_words (set[str]): Set of unique words to encode input.
    @param current_state (int): Index of current state.
    @param previous_state (int): Index of previous state.
    @param preferences (dict[str: str | None]): Preference dictionary,
        with content from user.
    @param all_areas (list[str]): list with all unique areas.
    @param all_food_types (list[str]): list with all unique food types.
    @param all_price_ranges (list[str]): list with all unique price 
        ranges.
    @param valid_restaurant_options (list[dict[str : str]]): All 
        currently known to be valid restaurant options.
    @param state_transitions (list[dict[str : function]]): The state
        transition diagram as a data structure.
    """
    def __init__(
        self,
        model: Any, 
        set_of_words: str, 
        verbose: bool=True,
        log_output: bool=True,
        log_filename: str=None,
    )-> None:
        """
        Initializer for state transition object.

        @param model (Any): Machine learning model that takes a bag-of-
            words representation of a user input and outputs a label.
        @param set_of_words (str): A set of unique words present in 
            training data, such that the user input can be bagged.
        @param verbose (bool): Print model output or not. (DEFAULT=True)
        @param log_output (bool): Log the output to txt file or not. 
            (DEFAULT=True)
        @param log_filename (str): Name of log file. (DEFAULT=None)
        """
        self.df_restaurants = pd.read_csv("restaurant_info.csv")
        self.model = model
        self.set_of_words = set_of_words
        self.VERBOSE = verbose
        self._LOG_OUTPUT = log_output
        if log_filename is not None:
            self._log_file = open(log_filename, "a")
        else:
            self._log_file = None
        self.current_state = 0
        self.previous_state = 0
        self.preferences = {
            "area" : None,
            "food_type" : None,
            "price_range" : None,
            "touristic" : None,
            "assigned_seats" : None,
            "children" : None,
            "romantic" : None
        }
        self.all_areas = \
            self.df_restaurants['area'].dropna().unique().tolist()
        self.all_food_types = \
            self.df_restaurants['food'].dropna().unique().tolist()
        self.all_price_ranges = \
            self.df_restaurants['pricerange'].dropna().unique().tolist()
        self.valid_restaurant_options = []
        self._current_restaurant_index = -1
        self._predicted_label = None
        self.state_transitions = [
            { # State 0
                "null"   : lambda : 
                    "Hello, welcome to the Cambridge restaurant system? "
                    "You can ask for restaurants by area, price range or food "
                    "type. How may I help you?",
                "inform" : self._preference_switch_case,
                "other"  : self._preference_switch_case,
            },
            { # State 1
                "null"   : lambda : "What part of town do you have in mind?",
                "inform" : self._preference_switch_case,
                "other"  : self._preference_switch_case,
            },
            { # State 2
                "null"   : lambda : "What kind of food would you like?",
                "inform" : self._preference_switch_case,
                "other"  : self._preference_switch_case,
            },
            { # State 3
                "null"   : lambda : 
                    "Would you like something in the cheap, moderate, or "
                    "expensive price range?",
                "inform" : self._preference_switch_case,
                "other"  : self._preference_switch_case,
            },
            { # State 4
                "null"   : self._confirm_preferences,
                "inform" : self._preference_switch_case,
                "deny"   : lambda : 9,
                "negate" : lambda : 9,
                "affirm" : self._check_options_switch_case,
                "ack"    : self._check_options_switch_case,
                "other"  : self._preference_switch_case,
            },
            { # State 5
                "null"   : lambda : 
                    "I'm sorry but there are no restaurants fitting your "
                    "criteria. Please change your requirements.",
                "inform" : self._preference_switch_case,
                "other"  : self._preference_switch_case,
            },
            { # State 6
                "null"     : self._suggest_restaurant,
                "deny"     : lambda : 9,
                "negate"   : lambda : 9,
                "ack"      : lambda : 8,
                "thankyou" : lambda : 8,
                "bye"      : lambda : 8,
                "request"  : lambda : 7,
                "reqalts"  : lambda : 6, 
                "reqmore"  : lambda : 6,
                "other"    : self._preference_switch_case,
            },
            { # State 7
                "null"     : lambda : self.user_requested_information,
                "ack"      : lambda : 8,
                "thankyou" : lambda : 8,
                "bye"      : lambda : 8,
                "request"  : lambda : 7,
                "reqalts"  : lambda : 6,
                "reqmore"  : lambda : 6,
                "other"    : lambda : 7,
            },
            { # State 8
                "null"     : lambda : "Enjoy your dinner.",
            },
            { # State 9
                "null"   : lambda : 
                    "I'm sorry, please provide updated versions of your "
                    "requirements. You can ask restaurants by area, "
                    "price range or food type.",
                "inform" : self._preference_switch_case,
                "other"  : self._preference_switch_case,
            },
            { # State 10
                "null"     : lambda : 
                    "Do you have any other preferences? "
                    "If so, please provide them",
                "deny"     : lambda : 6,
                "negate"   : lambda : 6,
                "inform"   : self._check_special_options_switch_case,
                "other"    : lambda : 10,
            },
        ]
        self._print_system(self.state_transitions[0]["null"]())

    def __del__(self):
        if self._log_file is not None:
            self._log_file.write("\nClosing...\n\n")
            self._log_file.close()

    def _preference_switch_case(self)-> int:
        """
        Redirect user to the right preference state for prompting.

        This function resembles the triple switch case created in the
        state transition diagram. In order, it will redirect to area,
        food type and price range states. If all preferences are known,
        it will send the user to state 4.

        @return (int): state number to redirect user to.
        """
        if self.preferences["area"] is None:
            return 1
        elif self.preferences["food_type"] is None:
            return 2
        elif self.preferences["price_range"] is None:
            return 3
        else:
            return 4

    def _check_options_switch_case(self)-> int:
        """
        Filters restaurants based on user preferences 

        This function filters the restaurants in df_restaurants on user
        preferences (area, food_type and price_range) and puts it in 
        valid_restaurant_options in a randomised order

        @return (int): State number to redirect user to: 5 for no 
            matches, 6 for matches.
        """
        df = self.df_restaurants.copy()
        for key, value in self.preferences.items():
            if value == "dontcare":
                continue
            if key == "area":
                df = df[df["area"] == value]
            elif key == "food_type":
                df = df[df["food"] == value]
            elif key == "price_range":
                df = df[df["pricerange"] == value] 

        if df.empty:
            self.valid_restaurant_options = []
            self._current_restaurant_index = -1
            return 5 # = no matching restaurant
        
        df = df.sample(frac=1)
        self.valid_restaurant_options = df.to_dict(orient = "records")
        return 10 # = yes

    def _check_special_options_switch_case(self)-> int:
        """
        Filters restaurants based on special user preferences 

        This function filters the restaurants based on the new logic 
        rules introduced in 1c. It orders the restaurants in the following way:
        - exact matches first
        - matches that hold contradictions but partly match the requirements

        @return (int): State number to redirect user to: 5 for no 
            matches, 6 for matches.
        """
        def exact_match_score(r: dict) -> int: 
            score = 0
            for key, value in self.preferences.items():
                if key not in ["touristic", "assigned seats", "children", "romantic"]:
                    continue
                if value is None:
                    continue

                if key in ["touristic", "romantic"]:
                    values = r.get(key)
                    if not values:
                        continue

                    has_true = any(val for val, reason in values)
                    has_false = any(not val for val, reason in values)

                    if (value and has_true and not has_false) or (not value and has_false and not has_true):
                        score += 2
                    elif (value and has_true and has_false) or (not value and has_false and has_true):
                        score += 1

                else:
                    if r.get(key) == value:
                        score += 2

            return score
        
        new_options = [
            self._apply_inference_rules(r.copy()) for r in \
                self.valid_restaurant_options
        ]
 
        for key, value in self.preferences.items():
            if key not in [
                "touristic", 
                "assigned seats", 
                "children", 
                "romantic"
            ]:
                continue
            if value is None:
                continue
            if key in ["touristic", "romantic"]:
                new_options = [
                    r for r in new_options
                    if any(val == value for val, _ in (r.get(key) or []))
                ]
            else:
                new_options = [r for r in new_options if r.get(key) == value]

        new_options.sort(key=exact_match_score, reverse=True)

        self.valid_restaurant_options = new_options

        if not new_options:
            self.valid_restaurant_options = []
            self._current_restaurant_index = -1
            return 5 # = no matches
        
        return 6 # = matches found

    def _apply_inference_rules(self, r: dict) -> dict:
        """
        apply the 6 inference rules to a restaurant.

        This function extends the restaurant dictionary with new 
        inferred properties.

        @param r (dict): A restaurant dictionary.
        
        @return (dict): The restaurant dictionary updated with inferred 
            properties.
        """

        multi_value_properties = {
            "touristic": [],
            "romantic": [],
        }

        single_value_properties = ["assigned_seats", "children"]

        if r.get("pricerange") == "cheap" and r.get("food_quality") == "good":
            multi_value_properties["touristic"].append(
                (True, "a cheap restaurant with good food attracts tourists")
            )
        if r.get("food") == "romanian":
            multi_value_properties["touristic"].append(
                (False, "romanian cuisine unknown for most tourists")
            )
        if r.get("crowdedness") == "busy":
            r["assigned_seats"] = True
        if r.get("length_of_stay") == "long":
            r["children"] = False
        if r.get("crowdedness") == "busy":
            multi_value_properties["romantic"].append(
                (False, "a busy restaurant is not romantic")
            )
        if r.get("length_of_stay") == "long":
            multi_value_properties["romantic"].append(
                (True, "spending a long time in a restaurant is romantic")
            )

        for properties, values in multi_value_properties.items():
            if values:
                r[properties] = values
            else:
                r[properties] = None
        for properties in single_value_properties:
            if properties not in r:
                r[properties] = None

        return r

    def _suggest_restaurant(self)-> str:
        """
        Create prompt to inform user of a restaurant matching their 
        criteria.

        `self.valid_restaurant_options` will contain a list of valid
        restaurants matching the user criteria. Each time this function 
        is called, the next valid restaurant will be found and a system
        output is constructed using it. If only a single restaurant is
        available, it will keep suggesting the same one.

        @return (str): System prompt to ask user.
        """
        if \
            (len(self.valid_restaurant_options) -1) > \
            self._current_restaurant_index \
        :
            self._current_restaurant_index += 1  
        else:
            self._current_restaurant_index = 0
        restaurant = \
            self.valid_restaurant_options[self._current_restaurant_index]
        
        restaurant_description = (
            f"{restaurant["restaurantname"]} is a nice place in the " 
            f"{restaurant["area"]} of town serving tasty {restaurant["food"]}"
            f" food, and the prices are {restaurant["pricerange"]}."
        )

        extra_description = []

        active_preferences = [
            key for key in ["touristic", "romantic", "assigned_seats", "children"]
            if self.preferences.get(key) is not None
        ]
        for property in active_preferences:
            if property in ["touristic", "romantic"]:
                values = restaurant.get(property)
                if values:
                    true_reasons = [reason for val, reason in values if val]
                    false_reasons = [reason for val, reason in values if not val]

                    if true_reasons:
                        extra_description.append(
                            "The restaurant might be considered "
                            f"{property} because "
                            + "; ".join(true_reasons) + "."
                        )
                    if false_reasons:
                        extra_description.append(
                            "The restaurant might not be considered "
                            f"{property} because "
                            + "; ".join(false_reasons) + "."
                        )

            if property == "assigned_seats" and restaurant.get("assigned_seats") is True:
                extra_description.append(
                    "The restaurant has assigned seats due to it being busy."
                )
            if property == "children" and restaurant.get("children") is False:
                extra_description.append(
                    "The restaurant is not advisable for children "
                    "because people tend to spend a long time here."
                )
            restaurant_description += "\n" + "\n".join(extra_description)
        return restaurant_description

    def _confirm_preferences(self)-> str:
        """
        Create prompt to ask user to confirm their preferences.

        Once in state 4, the user will be asked to confirm their
        preferences. This function currently prefers confirming area,
        then food type, then price. Each will be skipped if the user
        does not have a clear preference. The price will always be 
        confirmed, preferred or not. The function only asks for one
        confirmation

        @return (str): System prompt to ask user.
        """
        if self.preferences["area"] is not None and \
            self.preferences["area"] != "dontcare":
            return \
                "Did you say you are looking for a restaurant in the " \
                f"{self.preferences["area"]} of town?"
        if self.preferences["food_type"] is not None and \
            self.preferences["food_type"] != "dontcare":
            return \
                f"You are looking for a {self.preferences["food_type"]} " \
                "restaurant right?"
        price_range_to_confirm = {
            "cheap" : "in the cheap",
            "moderate" : "in the moderate",
            "expensive" : "in the expensive",
            "dontcare" : "and you dont care about the"
        }
        return \
            "Let me confirm , You are looking for a restaurant " \
            f"{price_range_to_confirm[self.preferences["price_range"]]} " \
            "price range right?"
    
    def _closest_match(
        self, 
        word: str, 
        candidates: list[str], 
        max_distance: int=3
    )-> tuple[None | str, None | int]:
        """
        Find the word in the candidates domain with the closest 
        Levenshtein distance to a given a user given word. 

        This function is used for when user inputs don't exactly match 
        an existing preference. It is used to correct for spelling 
        mistakes. Returns the closest word in a given domain. If 
        multiple words have the same levenshtein distance, a random word
        is chosen from the list with closest words. Returns None if no 
        candidate is within the given maximum distance

        @param word (str): The input word to match given by the user.
        @param candidates (List[str]): List of valid domain strings to 
            compare against (self.all_areas, self.all_food_types, 
            self.all_price_ranges).
        @param max_distance (int): maximum allowed Levenshtein distance 
            to accept a match. (DEFAULT=3)

        @return (Optional[str]): Closest matching string from candidates
            or None if no match within max distance.
        @return (Optional[int]): Distance for the closest match.
        """
        closest_matches = []
        min_dist = max_distance + 1

        for cand in candidates:
            dist = Levenshtein.distance(word, cand)
            if dist > max_distance:
                continue
            if dist < min_dist:
                min_dist = dist
                closest_matches = [cand]
            elif dist == min_dist:
                closest_matches.append(cand)

        if not closest_matches:
            return None, None
        return random.choice(closest_matches), min_dist

    def _extract_information(self, user_input: str)-> None:
        """
        Extraction function for information provided by the user in an
        inform prompt.

        Once the system classifies a user prompt as `inform`, this 
        function will be called. It will attempt to parse the
        information supplied by the user. If successful, this 
        information will be saved and the function exists. If not 
        successful, nothing will be saved, but the function still exits.

        @param user_input (str): The entire sentence provided by the
            user, in lowercase.
        """
        def helper(word: str, conditions: str | list[str])-> bool:
            min_distance = float("inf")
            updated = False
            best_condition = None
            best_preference = None
            for condition in conditions if type(conditions) == list \
                else [conditions]:
                preference_dict = KEYWORDS[condition]
                for preference, synonyms in preference_dict.items():
                    closest_match, distance = self._closest_match(
                        word, 
                        synonyms, 
                        min(3, len(word)-1)
                    )
                    if closest_match is not None and distance < min_distance:
                        best_condition = condition
                        best_preference = preference
                        min_distance = distance
                        updated = True
            if updated:
                self.preferences[best_condition] = best_preference
                if self.VERBOSE:
                    print(f"Updated preferences: {best_condition} is now {best_preference}")
                    print(self.preferences)
            return updated
    
        # comment in the [1:] for manual label inputting
        split_user_input = user_input.split() # [1:] 
        # Pattern matching for food type.
        if "food" in split_user_input:
            i = split_user_input.index("food")
            if i > 0:
                if not helper(
                    split_user_input[i-1], 
                    ["price_range", "food_type"]
                ):
                    self.preferences["food_type"] = split_user_input[i-1]
        if "serves" in split_user_input:
            i = split_user_input.index("serves")
            if i < len(split_user_input) - 1:
                if not helper(split_user_input[i+1], "food_type"):
                    self.preferences["food_type"] = split_user_input[i+1]
        if "serving" in split_user_input:
            i = split_user_input.index("serving")
            if i < len(split_user_input) - 1:
                if not helper(split_user_input[i+1], "food_type"):
                    self.preferences["food_type"] = split_user_input[i+1]
        if "restaurant" in split_user_input:
            i = split_user_input.index("restaurant")
            if i > 0:
                if not helper(
                    split_user_input[i-1], 
                    ["price_range", "food_type"]
                ):
                    if len(split_user_input[i-1]) > 3:
                        self.preferences["food_type"] = split_user_input[i-1]
        # Pattern matching for location.
        if "anywhere" in split_user_input or \
            "any part" in user_input or \
            "any where" in user_input or\
            "any area" in user_input \
        :
            self.preferences["area"] = "dontcare"
        if "in the " in user_input:
            i = user_input.index("in the ")
            if i + 8 < len(user_input):
                i = split_user_input.index(user_input[i+7:].split()[0])
                helper(split_user_input[i], "area")
        if "part" in split_user_input:
            i = split_user_input.index("part")
            if i > 0:
                helper(split_user_input[i-1], "area")
        
        
        # Pattern matching for price_range.
        if "price" in split_user_input:
            i = split_user_input.index("price")
            if i > 0:
                helper(split_user_input[i-1], "price_range")
        if "priced" in split_user_input:
            i = split_user_input.index("priced")
            if i > 0:
                helper(split_user_input[i-1], "price_range")

        # Catch for when user directly replies to question.
        if ("dont care" in user_input or "any" in split_user_input) and \
            self.previous_state in [1,2,3]:
            lookup = ["area", "food_type", "price_range"]
            self.preferences[lookup[self.previous_state - 1]] = "dontcare"

        # If user only says 1 word.
        if len(split_user_input) == 1:
            helper(split_user_input[0], ["price_range", "food_type", "area"])


        # Additional Preferences
        for special_key in [
            "touristic", 
            "assigned_seats", 
            "children", 
            "romantic"
        ]:
            for word in split_user_input:
                helper(word, special_key)

        if self.VERBOSE:
            print(
                "\t\t\033[0;30mUpdated user preferences: "
                f"'{self.preferences}'.\033[0;37m"
            )

    def _lookup_information(self, user_input: str)-> None:
        """
        Lookup function that extracts user requested information from
        database.

        When user input is classified as "request", this function will
        be called with the user input. This function will then try to 
        parse the user input and extract their intentions. Once found,
        the database will be searched to find a suitable answer to the
        request.

        @param user_input (str): The entire sentence provided by the
            user, in lowercase.
        """
        # If a user tries to lookup at the wrong time, exit.
        if len(self.valid_restaurant_options) == 0:
            return
        restaurant = \
            self.valid_restaurant_options[self._current_restaurant_index]

        if "phone" in user_input:
            self.user_requested_information = \
                f"The phone number of the {restaurant["restaurantname"]} is " \
                f"{restaurant["phone"]}"
        elif "address" in user_input:
            self.user_requested_information = \
                f"Sure, {restaurant["restaurantname"]} is on " \
                f"{restaurant["addr"]}"
        elif "postcode" in user_input:
            self.user_requested_information = \
                f"The post code of {restaurant["restaurantname"]} is " \
                f"{restaurant["postcode"]}"
        else:
            self.user_requested_information = \
                f"{restaurant["restaurantname"]} is a nice place in the " \
                f"{restaurant["area"]} of town serving tasty " \
                f"{restaurant["food"]} food, and the prices are " \
                f"{restaurant["pricerange"]}."

    def _print_system(self, output: str)-> None:
        """
        Prints the system prompt in a fancy ANSII colour.

        Prints the `System: ` prefix in bold and blue.
        Prints the contents in `output` in non-bold blue.

        @param output (str): string to print
        """
        if self._LOG_OUTPUT:
            self._log_file.write(f"System: {output}\n")
        if config.USE_ALL_CAPS:
            output = output.upper()
        time.sleep(3 * config.USE_SYSTEM_OUTPUT_DELAY)

        if config.TEXT_TO_SPEECH_OUTPUT:
            tts.speak(output)
            if self.VERBOSE:
                print(
                    f"\t\033[0;30mModel currently speaking: '{output}'.\033[0;37m"
                )
        else:
            print(f"\033[1;34mSystem: \033[0;34m{output}\033[0;37m")


    def transition(self, user_input: str)-> None:
        """
        Transition function to move through states.

        Traverses self.state_transitions based on the user input and
        the corresponding label predicted by the self.model.

        @param user_input (str): Entire user input, without being 
            processed.
        """
        if self._LOG_OUTPUT:
            self._log_file.write(f"User: {user_input}\n")

        parsed_input = parse_data.bag_single_sentence(
            user_input.strip().lower().split(), 
            self.set_of_words
        )
        if config.USE_SECOND_BASELINE_INSTEAD:
            self._predicted_label = rule_based_baseline(
                [user_input.strip().lower().split()]
            )[0]
        else:
            self._predicted_label = self.model.predict([parsed_input])[0]

        # This fix prevents the issue we had with misspelling of single 
        # words.
        if \
            len(user_input.strip().lower().split()) == 1 and \
            self._predicted_label == "null" \
        :
            self._predicted_label = "inform"

        # Comment in for manual labels.
        # self._predicted_label = user_input.split()[0] 
        if self.VERBOSE:
            print(
                "\t\033[0;30mModel predicts "
                f"'{self._predicted_label}'.\033[0;37m"
            )

        self.previous_state = self.current_state
        
        # If label is inform, try to extract information.
        if self._predicted_label == "inform":
            self._extract_information(user_input.strip().lower())
        # If label is inform, try to extract information.
        elif self._predicted_label == "request":
            self._lookup_information(user_input.strip().lower())
        # If label is reset, reset the entire class
        elif self._predicted_label == "restart":
            if self.VERBOSE:
                print(f"\t\033[0;30mWiping cache and resetting...\033[0;37m")
            self.__init__(self.model, self.set_of_words, self.VERBOSE)
            return 0

        try:
            transition_action = \
                self.state_transitions[self.current_state][
                    self._predicted_label
                ]
        except KeyError: # If transition does not exist, try "other".
            try:
                transition_action = \
                    self.state_transitions[self.current_state]["other"]
            except KeyError: # If it still does not exist, exit.
                print(
                    f"\033[0;31mCurrent state (\033[1;31m{self.current_state}"
                    "\033[0;31m) has no state option for the predicted label ("
                    f"\033[1;31m{self._predicted_label}\033[0;31m), try again."
                    "\033[0;37m"
                )
                return 0
        if self.VERBOSE:    
            print(
                "\t\033[0;30mTransitioning to state "
                f"{
                    transition_action() if self._predicted_label != "null" 
                    else self.current_state
                }"
                "\033[0;37m"
            )
        self.current_state = \
            transition_action() if self._predicted_label != "null" \
                else self.current_state
        self._print_system(
            self.state_transitions[self.current_state]["null"]()
        )

        if self.current_state == 8:
            return -1
