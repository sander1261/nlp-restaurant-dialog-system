# Import packages
import keras
from keras import layers
from keras.optimizers import Adam
import numpy as np
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf

from evaluation import evaluate
from parse_data import parse_data


RANDOM_STATE = 42 # for network initialization
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

class FFNN:
    """
    Simple wrapper class for keras Sequential, that implements a new 
    predict method

    # Public methods
    @method predict(input): Prediction method that takes a list of bag
        of word objects and returns actual labels as strings.

    # Public variables
    @param model (keras.Sequential): Model to override predict for
    @param
    """
    def __init__(self, model: keras.Sequential, all_labels: list[str]):
        """
        Initializer for FFNN.

        @param model (keras.Sequential): Model to override predict for.
        @param all_labels (list[str]): All labels present in test data.
        """
        self.model = model
        self._le = LabelEncoder()
        self._le.fit(all_labels)

    def predict(self, input: list[list[int]])-> list[str]:
        """
        Prediction method that takes a list of bag of word objects and
        returns actual labels as strings.

        @param input (list[list[int]]): list of datapoints as bag of 
            words.

        @return (list[str]): list of strings, corresponding to input by
            index.
        """
        predictions = np.argmax(
            self.model.predict(np.array(input), verbose=False), 
            axis=1
        )
        return self._le.inverse_transform(predictions)

def train_FFNN(
    x_train: list[list[int]],
    x_test: list[list[int]],
    y_train: list[str],
    y_test: list[str],
    epochs: int=1,
    do_evaluation: bool=True,
    use_cache: bool=True
)-> keras.Sequential:
    """
    Train Feed Forward Neural Network.

    Test data only used if do_evaluation

    @param x_train (list[list[int]]): Training input as bag of words.
    @param x_test (list[list[int]]): Test input as bag of words.
    @param y_train (list[str]): Training labels as strings.
    @param y_test (list[str]): Test labels as strings.
    @param epochs (int): Number of epochs to train. (DEFAULT=1)
    @param do_evaluation (bool): Perform evaluation if True.
        (DEFAULT: True)
    @param use_cache (bool): Try to use cache to load model. 
        (DEFAULT=True)

    @return (DecisionTreeClassifier) Trained tree.
    """
    def _train(x_train, x_test, y_train, epochs):
        # Creating our model
        # - one input layer
        # - 2 hidden layers (we found that this produced the best results)
        # - one output later with a softmax activation function
        model : keras.Sequential = keras.Sequential([
            layers.Input(shape=(len(x_train[0]),)),      
            layers.Dense(256, activation="relu"), 
            layers.Dense(64, activation="relu"),  
            layers.Dense(15, activation="softmax") 
        ])
        # We use the Adam optimizer.
        optimizer = Adam(learning_rate=0.001)

        # Convert input.
        x_train = np.array(x_train)
        x_test = np.array(x_test)

        # Encode all labels to integers, and fit on all labels to make 
        # sure we can invert them back to labels later on.
        le = LabelEncoder()
        all_labels = np.concatenate([y_train, y_test])
        le.fit(all_labels)
        y_train_enc = le.transform(y_train)

        # Compile the model and train on training data
        model.compile(
            optimizer=optimizer,
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )
        model.fit(x_train, y_train_enc, epochs=epochs)

        model.save("cache/cached_model.keras")

        return model

    if use_cache:
        try:
            model = keras.saving.load_model("cache/cached_model.keras")
        except:
            print("No cache was found, training model instead...")
            model = _train(x_train, x_test, y_train, epochs)
    else:
        model = _train(x_train, x_test, y_train, epochs)

    if do_evaluation:
        # Calculate predictions on test data
        y_test_predict = np.argmax(model.predict(x_test), axis=1)

        # Inverse transform to obtain the labels again (this is nice for printing the output)
        le = LabelEncoder()
        all_labels = np.concatenate([y_train, y_test])
        le.fit(all_labels)
        y_test_predict_labels = le.inverse_transform(y_test_predict)
        # Train data not currently evaluated
        # y_train_predict = np.argmax(model.predict(x_train), axis=1)
        # y_train_labels = le.inverse_transform(y_train_enc)
        # y_train_predict_labels = le.inverse_transform(y_train_predict)

        evaluate(y_test_predict_labels, y_test)
    return model


if __name__ == "__main__":
    print(
        "You opted to run the FFNN file stand-alone. " 
        "This will run several NNs and display their results."
    )
    print("----------------------------------------------")
    print("FIRST EXPERIMENTS USING DATA WITH DUPLICATION:")
    print("----------------------------------------------")
    train_X, test_X, train_y, test_y, _ = parse_data(do_drop_duplicates=False)
    print("Neural Network:")
    train_FFNN(
        train_X, 
        test_X, 
        train_y, 
        test_y, 
        10,
        True
    )
    print("-----------------------------------------------")
    print("NOW EXPERIMENTS USING DATA WITHOUT DUPLICATION:")
    print("-----------------------------------------------")
    train_X, test_X, train_y, test_y, _ = parse_data(do_drop_duplicates=True)
    print("Neural Network:")
    train_FFNN(
        train_X, 
        test_X, 
        train_y, 
        test_y, 
        1,
        True
    )