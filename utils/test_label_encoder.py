import pandas as pd
import torch


class LabelEncoder:
    """
    Converts FSD50K labels into multi-hot vectors.
    """

    def __init__(self, vocabulary_csv):

        self.vocabulary = pd.read_csv(
            vocabulary_csv,
            header=None,
        )

        self.class_to_index = {}
        self.index_to_class = {}

        for _, row in self.vocabulary.iterrows():

            class_index = int(row[0])
            class_name = row[1]

            self.class_to_index[class_name] = class_index
            self.index_to_class[class_index] = class_name

        self.num_classes = len(self.class_to_index)

        print(f"Loaded {self.num_classes} classes.")

    def encode(self, labels):
        """
        Converts:
            'Dog,Speech'

        into

            Tensor([0,1,0,1,...])
        """

        target = torch.zeros(self.num_classes)

        labels = labels.split(",")

        for label in labels:

            label = label.strip()

            if label in self.class_to_index:

                idx = self.class_to_index[label]

                target[idx] = 1.0

        return target

    def decode(self, prediction, threshold=0.5):
        """
        Converts prediction tensor back to class names.
        """

        prediction = prediction.cpu()

        classes = []

        for idx, value in enumerate(prediction):

            if value >= threshold:

                classes.append(
                    self.index_to_class[idx]
                )

        return classes