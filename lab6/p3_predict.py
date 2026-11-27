"""Пункт 2: загрузка сохранённой модели и распознавание одного файла."""
import argparse
from pathlib import Path

import numpy as np

from common import CLASSES, RESULTS, keras, read_image


def predict_image(path, model_path=RESULTS / 'monkeys.keras'):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Изображение не найдено: {path}')
    if not Path(model_path).is_file():
        raise FileNotFoundError('Модель не найдена. Запустите p2_train.py')
    model = keras.models.load_model(model_path, compile=False)
    image = read_image(path)
    probabilities = model.predict(image[None], verbose=0)[0]
    assert np.isfinite(probabilities).all() and np.isclose(probabilities.sum(), 1, atol=1e-5)
    for index in np.argsort(probabilities)[::-1][:3]:
        _, latin, russian = CLASSES[index]
        print(f'{russian} ({latin}): {probabilities[index]:.2%}')
    print('Вероятности относятся только к десяти видам набора, это не гарантия правильности.')
    return probabilities


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Распознавание вида обезьяны на фотографии')
    parser.add_argument('image', nargs='?', help='Путь к JPG/PNG; без аргумента откроется выбор файла')
    args = parser.parse_args()
    image_path = args.image
    if not image_path:
        import tkinter as tk
        from tkinter.filedialog import askopenfilename
        root = tk.Tk()
        root.withdraw()
        image_path = askopenfilename(title='Выберите фотографию обезьяны',
                                     filetypes=[('Изображения', '*.jpg *.jpeg *.png *.webp'), ('Все файлы', '*.*')])
        root.destroy()
    if image_path:
        predict_image(image_path)
