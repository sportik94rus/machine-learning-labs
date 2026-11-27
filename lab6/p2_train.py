"""Обучение новой головы, затем настоящее дообучение последних слоёв MobileNetV2."""
import json
import time

import numpy as np
import pandas as pd

from common import CLASSES, RESULTS, SEED, SIZE, compile_model, keras, load_split, torch


def make_model():
    base = keras.applications.MobileNetV2(include_top=False, weights='imagenet',
                                         input_shape=(SIZE, SIZE, 3))
    base.trainable = False
    inputs = keras.Input((SIZE, SIZE, 3), name='image_rgb_0_255')
    x = keras.layers.RandomFlip('horizontal', seed=SEED, name='flip')(inputs)
    x = keras.layers.RandomRotation(0.05, seed=SEED, name='rotation')(x)
    x = keras.layers.Rescaling(1 / 127.5, offset=-1, name='scale_to_minus1_plus1')(x)
    # BatchNorm остаётся в режиме inference и после разморозки свёрток.
    x = base(x, training=False)
    x = keras.layers.GlobalAveragePooling2D(name='global_average')(x)
    x = keras.layers.Dropout(0.2, seed=SEED, name='dropout')(x)
    outputs = keras.layers.Dense(10, activation='softmax', name='species')(x)
    return keras.Model(inputs, outputs, name='monkey_species'), base


def train_stage(model, X, y, X_val, y_val, name, epochs, rate):
    compile_model(model, rate)
    start = time.perf_counter()
    history = model.fit(X, y, validation_data=(X_val, y_val), batch_size=32,
                        epochs=epochs, shuffle=True, verbose=2,
                        callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss', patience=3,
                                                                 restore_best_weights=True)])
    history_frame = pd.DataFrame(history.history)
    history_frame.insert(0, 'epoch', np.arange(1, len(history_frame) + 1))
    history_frame.to_csv(RESULTS / f'{name}_history.csv', index=False)
    model.save(RESULTS / f'{name}.keras')
    score = model.evaluate(X_val, y_val, verbose=0, return_dict=True)
    return dict(epochs_completed=len(history_frame), max_epochs=epochs, learning_rate=rate,
                seconds=time.perf_counter()-start,
                trainable_parameters=sum(int(np.prod(w.shape)) for w in model.trainable_weights),
                validation={k: float(v) for k, v in score.items()},
                best_epoch=int(history_frame.val_loss.argmin())+1)


def main():
    keras.utils.set_random_seed(SEED)
    X, y, _ = load_split('train')
    X_val, y_val, _ = load_split('val')
    model, base = make_model()
    with (RESULTS / 'architecture.txt').open('w', encoding='utf-8') as out:
        model.summary(print_fn=lambda line: out.write(line+'\n'), expand_nested=True)
    frozen_before = [w.numpy().copy() for w in base.weights]
    head = train_stage(model, X, y, X_val, y_val, 'head', 10, 1e-3)
    frozen_unchanged = all(np.array_equal(a, w.numpy()) for a, w in zip(frozen_before, base.weights))
    assert frozen_unchanged, 'Замороженная основа изменилась при обучении головы'
    base.trainable = True
    for layer in base.layers:
        layer.trainable = False
    for layer in base.layers[-30:]:
        if not isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = True
    trainable_before = [w.numpy().copy() for w in base.trainable_weights]
    assert trainable_before
    tune = train_stage(model, X, y, X_val, y_val, 'finetuned', 8, 1e-5)
    conv_changed = any(not np.array_equal(a, w.numpy())
                       for a, w in zip(trainable_before, base.trainable_weights))
    assert conv_changed, 'При дообучении веса основы не изменились'
    # Выбор этапа по validation loss; тест здесь не загружается.
    chosen = 'finetuned' if tune['validation']['loss'] <= head['validation']['loss'] else 'head'
    selected = keras.models.load_model(RESULTS / f'{chosen}.keras', compile=False)
    selected.save(RESULTS / 'monkeys.keras')
    info = dict(keras_version=keras.__version__, torch_version=torch.__version__,
                device=str(model.weights[0].value.device), cuda_available=torch.cuda.is_available(),
                input_shape=[SIZE, SIZE, 3], backbone='MobileNetV2 ImageNet', classes=CLASSES,
                head=head, finetuned=tune, selected_stage=chosen,
                frozen_backbone_unchanged=frozen_unchanged, finetuned_backbone_changed=conv_changed,
                unfrozen_last_layers=30, batchnorm_frozen=True, batch_size=32, seed=SEED)
    (RESULTS / 'training_info.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
