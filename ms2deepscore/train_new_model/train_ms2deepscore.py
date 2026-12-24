"""A script that trains a MS2Deepscore model with default settings
This script is not needed for normally running MS2Deepscore, it is only needed to to train new models
"""
import json
import os
from pathlib import Path
from typing import Optional, Union

import numpy as np
from matplotlib import pyplot as plt

from ms2deepscore.models.load_model import load_model
from ms2deepscore.models.SiameseSpectralModel import (SiameseSpectralModel,
                                                      train)
from ms2deepscore.SettingsMS2Deepscore import SettingsMS2Deepscore
from ms2deepscore.train_new_model import TrainingBatchGenerator, create_spectrum_pair_generator
from ms2deepscore.train_new_model.inchikey_pair_selection_cross_ionmode import create_data_generator_across_ionmodes
from ms2deepscore.validation_loss_calculation.ValidationLossCalculator import \
    ValidationLossCalculator


def train_ms2ds_model(
        training_spectra,
        validation_spectra,
        results_folder,
        settings: SettingsMS2Deepscore,
        pair_data_folder: Union[str, Path, None] = None,
        ):
    """Full workflow to train a MS2DeepScore model.

    ``pair_data_folder`` is an explicit persistence/reuse location for the expensive
    training-pair preparation. Reusing the same folder skips pair preparation only
    when its manifest matches the current structural data and pair-selection settings.
    """
    # Make folder and save settings
    os.makedirs(results_folder, exist_ok=True)
    settings.save_to_file(os.path.join(results_folder, "settings.json"))
    if settings.balanced_sampling_across_ionmodes:
        train_generator = create_data_generator_across_ionmodes(
            training_spectra, settings=settings, pair_data_folder=pair_data_folder
        )
    else:
        spectrum_pair_generator = create_spectrum_pair_generator(
            training_spectra, settings=settings, pair_data_folder=pair_data_folder
        )
        train_generator = TrainingBatchGenerator(spectrum_pair_generator=spectrum_pair_generator, settings=settings)
    # Create a validation loss calculator
    validation_loss_calculator = ValidationLossCalculator(validation_spectra,
                                                          settings=settings)

    model = SiameseSpectralModel(settings=settings)

    output_model_file_name = os.path.join(results_folder, settings.model_file_name)

    history = train(model,
                    train_generator,
                    num_epochs=settings.epochs,
                    learning_rate=settings.learning_rate,
                    validation_loss_calculator=validation_loss_calculator,
                    patience=settings.patience,
                    loss_function=settings.loss_function,
                    checkpoint_filename=output_model_file_name, lambda_l1=0, lambda_l2=0)

    # `train` saves the model with the lowest validation loss to `output_model_file_name`,
    # but `model` itself ends with the weights of the last epoch. Restore the saved weights,
    # so that the ONNX export and the returned model (used to train the embedding evaluator)
    # are the same model as the saved checkpoint.
    if os.path.isfile(output_model_file_name) and np.isfinite(history["val_losses"]).any():
        model.load_state_dict(load_model(output_model_file_name).state_dict())
    model.export_to_onnx(results_folder)

    return model, history


def plot_history(losses, val_losses, file_name: Optional[str] = None):
    plt.plot(losses)
    plt.plot(val_losses)
    plt.title("model loss")
    plt.ylabel("loss")
    plt.xlabel("epoch")
    plt.legend(["train", "val"], loc="upper left")
    if file_name:
        plt.savefig(file_name)
    else:
        plt.show()


def save_history(file_name, history):
    def convert_np_to_list(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.float32):  # If there are any individual float32 items
            return float(obj)
        raise TypeError("Object not serializable")
    with open(file_name, "w") as file:
        json.dump(history, file, default=convert_np_to_list)
