"""Оценка сохранённых моделей на отложенном тесте и графики для отчёта."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from common import CLASSES, RESULTS, keras, load_split


def main():
    X, y, frame = load_split('test')
    results = []
    selected_stage = json.loads((RESULTS / 'training_info.json').read_text(encoding='utf-8'))['selected_stage']
    chosen_probs = None
    for stage in ['head', 'finetuned']:
        model = keras.models.load_model(RESULTS / f'{stage}.keras', compile=False)
        probs = model.predict(X, batch_size=32, verbose=0)
        pred = probs.argmax(axis=1)
        loss = float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-7, 1)).mean())
        results.append(dict(stage=stage, test_accuracy=accuracy_score(y, pred), test_loss=loss,
                            correct=int((pred == y).sum()), total=len(y)))
        if stage == selected_stage:
            chosen_probs = probs
    pd.DataFrame(results).to_csv(RESULTS / 'test_results.csv', index=False)
    pred = chosen_probs.argmax(axis=1)
    report = classification_report(y, pred, target_names=[c[1] for c in CLASSES], digits=4, zero_division=0)
    (RESULTS / 'classification_report.txt').write_text(report, encoding='utf-8')
    pd.DataFrame({'path': frame.path, 'true': y, 'predicted': pred,
                  'probability': chosen_probs.max(axis=1)}).to_csv(RESULTS / 'test_predictions.csv', index=False)
    np.save(RESULTS / 'test_probabilities.npy', chosen_probs)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    offset = 0
    for stage, color in [('head', '#2475c5'), ('finetuned', '#e57b22')]:
        history = pd.read_csv(RESULTS / f'{stage}_history.csv')
        epochs = history.epoch + offset
        for ax, metric in zip(axes, ['accuracy', 'loss']):
            ax.plot(epochs, history[metric], color=color, label=f'{stage} train')
            ax.plot(epochs, history[f'val_{metric}'], '--', color=color, label=f'{stage} validation')
            ax.set(xlabel='Эпоха', ylabel=metric)
            ax.grid(alpha=0.2)
        offset += len(history)
    for ax in axes:
        ax.legend(fontsize=8)
    fig.suptitle('Два этапа обучения: новый классификатор и дообучение свёрток')
    fig.tight_layout()
    fig.savefig(RESULTS / 'training.png', dpi=160)
    plt.close(fig)
    matrix = confusion_matrix(y, pred, labels=np.arange(10))
    np.savetxt(RESULTS / 'confusion.csv', matrix, delimiter=',', fmt='%d')
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(matrix, cmap='Blues')
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, str(value), ha='center', va='center',
                color='white' if value > matrix.max()/2 else 'black', fontsize=9)
    ax.set(xticks=range(10), yticks=range(10), xlabel='Предсказанный класс n0–n9',
           ylabel='Истинный класс n0–n9', title='Выбранная модель — отложенный тест')
    fig.tight_layout()
    fig.savefig(RESULTS / 'confusion.png', dpi=150)
    plt.close(fig)
    indices = [int(np.flatnonzero(y == i)[0]) for i in range(10)]
    fig, axes = plt.subplots(2, 5, figsize=(14, 7))
    for ax, i in zip(axes.flat, indices):
        ax.imshow(X[i].astype('uint8'))
        ax.set_title(f'Истина n{y[i]}, ответ n{pred[i]}\np={chosen_probs[i,pred[i]]:.1%}', fontsize=10)
        ax.axis('off')
    fig.tight_layout(h_pad=3)
    fig.savefig(RESULTS / 'examples.png', dpi=160)
    plt.close(fig)
    print(pd.DataFrame(results).to_string(index=False))
    print(report)


if __name__ == '__main__':
    main()
