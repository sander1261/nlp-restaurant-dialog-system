import pickle

from tqdm import tqdm
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42 # For train/test split.


def read_data(
    file_name: str="dialog_acts.dat"
)-> tuple[list[str], list[list[str]]]:
    """
    Open data file provided and read labels and sentences.

    Expects the data to be in format:
    [label] {space} [sentence]

    Outputs data in two containers:
    - labels, in format:
      [label_1, label_2, ..., label_n]
    - sentences, in format:
      [
        [word_1.1, word_1.2, ... word_1.m],  
        [word_2.1, word_2.2, ... word_2.m],  
        ..., 
        [word_n.1, word_n.2, ... word_n.m]
    ]

    @param file_name (str): File to read data from. 
        DEFAULT="dialog_acts.dat"
    
    @returns list[str]: labels
    @returns list[list[str]]: sentences
    """
    with open(file_name) as file:
        all_input_data = file.readlines()

    labels = [] 
    sentences = []
    for line in all_input_data:
        labels.append(line.split(' ')[0].lower())
        sentences.append(line[:-1].lower().split(' ')[1:])
    return labels, sentences

def drop_duplicates(
    labels: list[str], 
    sentences: list[list[str]]
)-> tuple[list[str], list[list[str]]]:
    """
    Drops duplicates form all sentences. 
    
    If labels vary, the first label will be kept (in order as provided).

    @param labels (list[str]): The labels for the data
    @param sentences (list[list[str]]): 
        The sentences that will be de-duplicated.
    
    @return (list[str]): The labels corresponding to the 
        de-duplicated sentences
    @return (list[list[str]]): The de-duplicated sentences.
    """
    non_duplicate_dict = {}
    for label, sentence in tqdm(zip(labels, sentences)):
        full_sentence = ' '.join(sentence)
        if full_sentence not in non_duplicate_dict:
            non_duplicate_dict[full_sentence] = label
    labels = list(non_duplicate_dict.values())
    sentences = list(non_duplicate_dict.keys())
    sentences = [sentence.split(' ') for sentence in sentences]
    return labels, sentences

def split_data(
    labels: list[str], 
    sentences: list[list[str]], 
    test_size: float=.15
)-> tuple[list[list[str]], list[list[str]], list[str], list[str]]:
    """
    Split the dataset into train and test parts.

    Function is not really needed for the current instance, but would
    allow for easier future expanding when taking into acount a dev set
    or cross validation.

    @param labels (list[str]): All the labels of the to be split data.
    @param sentences (list[list[str]]): All the data points 
        corresponding to the labels.
    @param test_size (foat): From 0 to 1, how much of the data should go
        to the test partition, as percentage. It tries to split the data
        as faithfully as possible.

    @return (list[list[str]]): Training sentences.
    @return (list[list[str]]): Test sentences.
    @return (list[str]): Labels for training sentences.
    @return (list[str]): Labels for test sentences.
    """
    train_X, test_X, train_y, test_y = train_test_split(
        sentences, 
        labels, 
        test_size=test_size, 
        random_state=RANDOM_STATE
    )
    
    # Quick checks to make sure the split went correctly. (Deprecated)
    assert len(train_X) == len(train_y), \
        "Somehow, your training data and labels are not of equal sizes"
    assert len(test_X) == len(test_y), \
        "Somehow, your testing data and labels are not of equal sizes"
    
    return train_X, test_X, train_y, test_y

def bag_single_sentence(
    sentence: list[str], 
    set_of_words: set[str]
)-> list[int]:
    """
    Bag a single sentence into words using a set wf words.

    @param sentence (list[str]): Sentence split into unique words.
    @param set_of_words (set[str]): Set object with only the unique 
        words in the training data.
    
    @return (list[int]): Bag of words representation of the input 
        sentence, based on the words available in the set provided.
    """
    # Below we add  1 for any unknown words.
    datapoint = [0]*(len(set_of_words) + 1) 
    for word in sentence:
        if word in set_of_words:
            for i, unique_word in enumerate(set_of_words):
                if word == unique_word:
                    datapoint[i] += 1
        # The else is only needed for non-training data, 
        # but left here to reduce code duplication. 
        # Minimal performance impact expected.
        else: 
            datapoint[-1] += 1
    return datapoint

def bag_of_words(
    train_X: list[list[str]], 
    test_X: list[list[str]], 
    train_y: list[str] | None=None, 
    test_y: list[str] | None=None
)-> tuple[list[list[int]], list[list[int]], list[str], list[str], set[str]]:   
    """
    Split sentences into bag of word representations

    Creates a set of unique words for the provided training sentences.
    For each sentence in both train and test sets, transforms said
    sentence to a bag of words representation. Also keeps a spare column
    at the end for any words that do not appear in the training data.

    Training and testing labels will be passed through for ease of use.
    If they are not provided they will not be returned.
    If only one is provided, it will not be returned.

    @param train_X (list[list[str]]): Training sentences.
    @param test_X (list[list[str]]): Testing sentences.
    @param train_y (list[str] | None): Training labels. (DEFAULT=NONE)
    @param test_y (list[str] | None): Testing labels. (DEFAULT=NONE)

    @return (list[list[int]]): Training sentences as bag of words.
    @return (list[list[int]]): Testing sentences as bag of words.
    @return (list[str]): Training labels.
    @return (list[str]): Testing labels.
    @return (set[str]): The unique set of words from training data.
    """
    # Use only train_X so we cant have columns for words that are not in
    # the test data.
    set_of_words = []
    for sentence in train_X: 
        set_of_words += sentence
    set_of_words = set(set_of_words) 

    # put in bag of words train
    BoW_train = []
    for sentence in tqdm(train_X, desc="Bagging training data"):
        BoW_train.append(bag_single_sentence(sentence, set_of_words))
    
    # put in bag of words test
    BoW_test = []
    for sentence in tqdm(test_X, desc="Bagging testing data"):
        BoW_test.append(bag_single_sentence(sentence, set_of_words))
    
    if train_y is None or test_y is None:
        return BoW_train, BoW_test, set_of_words
    return BoW_train, BoW_test, train_y, test_y, set_of_words

def _save_cache(cache_name, data):
    with open(cache_name, 'wb') as f:
        pickle.dump(data, f)

def _load_cache(cache_name):
    with open(cache_name, "rb") as f:
        data = pickle.load(f)
    return data

def parse_data(
    do_drop_duplicates: bool=False, 
    file_name: str="dialog_acts.dat",
    test_size: float=.15,
    do_bag_of_words: bool=True,
    use_cache: bool=True
)-> tuple[
        list[list[int]], 
        list[list[int]], 
        list[str], 
        list[str], 
        (set[str] | None)
    ] | tuple[
        list[list[str]], 
        list[list[str]], 
        list[str], 
        list[str], 
        (set[str] | None)
    ]:
    """
    Parse entire dataset provided.

    In order, calls functions:
    - read_data()
    - drop_duplicates()    *only if do_drop_duplicates
    - split_data()
    - bag_of_words()       *only if do_bag_of_words

    @param do_drop_duplicates (bool): (DEFAULT=False)
    @param file_name (str): (DEFAULT="dialog_acts.dat")
    @param test_size (float): (DEFAULT=.15)
    @param do_bag_of_words (bool): (DEFAULT=True)
    @param use_cache: Use cache if possible. (DEFAULT=True)

    @return (list[list[int]] | list[list[str]]): Training sentences, 
        either as bag of words or as list of strings with words.
    @return (list[list[int]] | list[list[str]]): Test sentences,
        either as bag of words or as list of strings with words.
    @return (list[str]): Labels for training sentences.
    @return (list[str]): Labels for test sentences.
    @return (set[str] | None): Set of unique words in training data.
        Only returned if `do_bag_of_words`.
    """
    if use_cache:
        cache_name = f"cache/parse_data_{file_name.split('.')[0]}"
        cache_name += "" if do_drop_duplicates else "_with-dupl"
        cache_name += "_BoW" if do_bag_of_words else ""
        try:
            [train_X, test_X, train_y, test_y, set_of_words] = \
                _load_cache(cache_name)
            return train_X, test_X, train_y, test_y, set_of_words
        except:
            None

    labels, sentences = read_data(file_name)
    if do_drop_duplicates:
        labels, sentences = drop_duplicates(labels, sentences)
    
    train_X, test_X, train_y, test_y = split_data(labels, sentences, test_size)
    print(
        f"Successfully split the dataset into {len(train_X)} training data "
        f"points ({len(train_X) / len(sentences) * 100:.2f}%) and "
        f"{len(test_X)} test data points "
        f"({len(test_X) / len(sentences) * 100:.2f}%)."
    )

    set_of_words = None
    if do_bag_of_words:
        train_X, test_X, train_y, test_y, set_of_words = \
            bag_of_words(train_X, test_X, train_y, test_y)
    if use_cache:
        _save_cache(
            cache_name, 
            [train_X, test_X, train_y, test_y, set_of_words]
        )
    return train_X, test_X, train_y, test_y, set_of_words


if __name__ == "__main__":
    print(
        "You decided to run the read_data file, which currently just " 
        "calls the parse_data function. This data will not be used. " 
        "Import the function and use it elsewhere instead."
    )
    parse_data()
