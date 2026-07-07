from pathlib import Path

import pandas as pd
import torch


class LabelDecoder:
    """
    Converts model probabilities into
    human-readable sound class names.
    """

    def __init__(self, vocabulary_csv):

        self.vocabulary = pd.read_csv(
            vocabulary_csv,
            header=None,
        )

        self.index_to_class = {}

        for _, row in self.vocabulary.iterrows():

            class_index = int(row[0])

            class_name = row[1]

            self.index_to_class[class_index] = class_name

        print(
            f"Loaded {len(self.index_to_class)} classes."
        )

    def decode(
        self,
        probabilities,
        threshold=0.5,
        top_k=None,
    ):
        """
        Args:
            probabilities : Tensor [200]
            threshold : minimum confidence
            top_k : return only top K classes

        Returns:
            List of dictionaries.
        """

        if isinstance(
            probabilities,
            torch.Tensor,
        ):
            probabilities = probabilities.cpu()

        predictions = []

        for index, score in enumerate(probabilities):

            score = float(score)

            if score >= threshold:

                predictions.append(
                    {
                        "class": self.index_to_class[index],
                        "confidence": score,
                    }
                )

        predictions.sort(
            key=lambda x: x["confidence"],
            reverse=True,
        )

        if top_k is not None:
            predictions = predictions[:top_k]

        return predictions