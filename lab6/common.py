"""Общие пути, Keras с backend PyTorch и одинаковое чтение изображений."""
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
os.environ['KERAS_BACKEND'] = 'torch'
os.environ['KERAS_HOME'] = str(BASE / 'keras_cache')

import keras
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

torch.set_num_threads(4)
DATA = BASE / 'data'
RESULTS = BASE / 'results'
RESULTS.mkdir(exist_ok=True)
SIZE = 160
SEED = 42
CLASSES = [
    ('n0', 'Alouatta palliata', 'Плащеносный ревун'),
    ('n1', 'Erythrocebus patas', 'Патас'),
    ('n2', 'Cacajao calvus', 'Лысый уакари'),
    ('n3', 'Macaca fuscata', 'Японский макак'),
    ('n4', 'Cebuella pygmaea', 'Карликовая игрунка'),
    ('n5', 'Cebus capucinus', 'Белолицый капуцин'),
    ('n6', 'Mico argentatus', 'Серебристая игрунка'),
    ('n7', 'Saimiri sciureus', 'Обыкновенная саймири'),
    ('n8', 'Aotus nigriceps', 'Черноголовая ночная обезьяна'),
    ('n9', 'Trachypithecus johnii', 'Нилгирийский лангур'),
]


def read_image(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert('RGB')
        image = image.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.float32)


def load_split(part):
    frame = pd.read_csv(DATA / 'split.csv')
    frame = frame[frame['split'] == part]
    if frame.empty:
        raise ValueError(f'Пустая выборка {part}; запустите p1_prepare.py')
    X = np.stack([read_image(DATA / p) for p in frame.path])
    y = frame.label.to_numpy(dtype=np.int64)
    return X, y, frame


def compile_model(model, learning_rate):
    model.compile(optimizer=keras.optimizers.Adam(learning_rate),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'], jit_compile=False)
