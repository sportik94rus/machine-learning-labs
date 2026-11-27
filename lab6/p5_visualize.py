"""Учебные иллюстрации свёртки, pooling, переноса и реальных карт признаков."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
import numpy as np

from common import CLASSES, RESULTS, keras, load_split

PICS = RESULTS / 'illustrations'
PICS.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11})


def grid(ax, matrix, title, highlight=None):
    ax.imshow(matrix, cmap='Blues', vmin=min(0, matrix.min()), vmax=max(1, matrix.max()))
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, f'{value:g}', ha='center', va='center',
                color='white' if value > matrix.max()*0.65 else 'black', fontsize=13)
    ax.set(title=title, xticks=[], yticks=[])
    if highlight:
        i, j, h, w = highlight
        ax.add_patch(Rectangle((j-0.5, i-0.5), w, h, fill=False, edgecolor='#e57b22', linewidth=3))


def box(ax, x, y, w, h, title, color='#e7edf4'):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor='#8194a8', linewidth=1.2))
    ax.text(x+w/2, y+h/2, title, ha='center', va='center', fontsize=16)


def main():
    image = np.array([[0, 0, 1, 1, 1], [0, 0, 1, 1, 1], [0, 0, 1, 1, 1],
                      [0, 0, 1, 1, 1], [0, 0, 1, 1, 1]])
    kernel = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
    out = np.array([[np.sum(image[i:i+3,j:j+3]*kernel) for j in range(3)] for i in range(3)])
    assert np.array_equal(out, np.tile([3, 3, 0], (3, 1)))
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    for row, column in enumerate([0, 1]):
        grid(axes[row, 0], image, f'Шаг {row+1}: окно сдвинуто на {column}', (0, column, 3, 3))
        grid(axes[row, 1], kernel, 'Тот же фильтр 3×3')
        partial = np.zeros((3, 3), dtype=int)
        partial[0, :column+1] = out[0, :column+1]
        grid(axes[row, 2], partial, 'Записали сумму произведений', (0, column, 1, 1))
    fig.suptitle('Свёртка: умножаем окно на фильтр, складываем и сдвигаем окно')
    fig.tight_layout()
    fig.savefig(PICS / 'convolution.png', dpi=160)
    plt.close(fig)

    values = np.array([[-2, 3, 1, 0], [4, -1, 2, 5], [0, -3, 6, 1], [2, 1, -2, 4]])
    activated = np.maximum(values, 0)
    pooled = activated.reshape(2, 2, 2, 2).max(axis=(1, 3))
    assert np.array_equal(pooled, [[4, 5], [2, 6]])
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    grid(axes[0], values, 'После свёртки')
    grid(axes[1], activated, 'ReLU: отрицательные → 0')
    grid(axes[2], pooled, 'MaxPooling 2×2: максимум окна')
    fig.suptitle('Учебный пример ReLU и MaxPooling — общий принцип CNN')
    fig.tight_layout()
    fig.savefig(PICS / 'relu_pooling.png', dpi=160)
    plt.close(fig)

    feature = np.array([[1, 3], [2, 6]])
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    grid(axes[0], feature, 'Одна карта признаков')
    grid(axes[1], np.array([[feature.max()]]), 'MaxPooling: максимум = 6')
    grid(axes[2], np.array([[feature.mean()]]), 'GlobalAveragePooling: среднее = 3')
    fig.suptitle('В нашей голове используется GlobalAveragePooling, а не MaxPooling')
    fig.tight_layout()
    fig.savefig(PICS / 'global_pooling.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.set(xlim=(0, 13), ylim=(0, 4)); ax.axis('off')
    blocks = [(0.1, 'RGB-фото\n160×160×3'), (2.7, 'Масштабирование\n0…255 → −1…1'),
              (5.3, 'MobileNetV2\n5×5×1280'), (7.9, 'Среднее по карте\n1280 чисел'),
              (10.5, 'Dropout + Dense\n10 вероятностей')]
    for x, title in blocks:
        box(ax, x, 1.5, 2.3, 1.3, title)
        if x < 10:
            ax.add_patch(FancyArrowPatch((x+2.3, 2.15), (x+2.6, 2.15), arrowstyle='->', mutation_scale=15))
    ax.text(6.5, 0.75, 'При обучении перед масштабированием: случайное отражение и небольшой поворот', ha='center')
    ax.set_title('Путь изображения через нашу модель', fontsize=15)
    fig.tight_layout()
    fig.savefig(PICS / 'pipeline.png', dpi=160)
    plt.close(fig)

    info = json.loads((RESULTS / 'training_info.json').read_text(encoding='utf-8'))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    descriptions = [('0 — исходная сеть', 'Готовые веса ImageNet', 'Исходный выход\nImageNet — удаляем', False),
                    ('1 — перенос обучения', 'Основа заморожена', 'Новый выход: 10 видов\nОбучаем только его', False),
                    ('2 — дообучение', 'Ранние слои заморожены', 'Последние свёртки +\nклассификатор обучаются', True)]
    for ax, (title, frozen, head, tune) in zip(axes, descriptions):
        ax.set(xlim=(0, 4), ylim=(0, 5)); ax.axis('off'); ax.set_title(title)
        box(ax, 0.25, 3.2, 3.5, 0.9, frozen)
        box(ax, 0.25, 2.05, 3.5, 0.9, 'Последние блоки основы', '#ffe6ca' if tune else '#e7edf4')
        box(ax, 0.25, 0.5, 3.5, 1.25, head, '#e7edf4' if title.startswith('0') else '#ffe6ca')
    fig.suptitle('Синий — фиксированные веса; оранжевый — изменяемые веса', fontsize=14)
    fig.tight_layout()
    fig.savefig(PICS / 'transfer_stages.png', dpi=160)
    plt.close(fig)

    X, y, _ = load_split('test')
    model = keras.models.load_model(RESULTS / 'monkeys.keras', compile=False)
    probabilities = model.predict(X[:1], verbose=0)[0]
    base = next(layer for layer in model.layers if isinstance(layer, keras.Model))
    maps_model = keras.Model(base.input, base.get_layer('Conv1_relu').output)
    maps = maps_model.predict(X[:1]/127.5-1, verbose=0)[0]
    channels = np.argsort(maps.var(axis=(0, 1)))[-8:]
    fig, axes = plt.subplots(3, 3, figsize=(9, 8))
    axes.flat[0].imshow(X[0].astype('uint8')); axes.flat[0].set_title('Исходное фото')
    for ax, channel in zip(list(axes.flat)[1:], channels):
        ax.imshow(maps[:, :, channel], cmap='viridis'); ax.set_title(f'Канал {channel}')
    for ax in axes.flat:
        ax.axis('off')
    fig.suptitle('Реальные карты признаков первого блока: разные фильтры дают разные отклики')
    fig.tight_layout()
    fig.savefig(PICS / 'feature_maps.png', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(X[0].astype('uint8')); axes[0].axis('off')
    axes[0].set_title(f'Истина: {CLASSES[y[0]][1]}')
    order = probabilities.argsort()[-5:]
    axes[1].barh([CLASSES[i][1] for i in order], probabilities[order])
    axes[1].set(xlim=(0, 1), xlabel='Вероятность softmax', title='Пять наибольших значений из десяти')
    fig.tight_layout()
    fig.savefig(PICS / 'prediction.png', dpi=160)
    plt.close(fig)
    print('Иллюстрации созданы:', PICS)


if __name__ == '__main__':
    main()
