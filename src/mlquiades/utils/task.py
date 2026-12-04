import keras

def task_config(task):
    if task == 'regression':
        return dict(
            hidden_activation='relu',
            out_activation='linear',
            loss='mse',
            monitor='val_mse',
            mode='min',
            keras_metrics=lambda: [keras.metrics.MeanSquaredError(name='mse'),
                                   keras.metrics.MeanAbsoluteError(name='mae')],
        )
    if task == 'classification':
        return dict(
            hidden_activation='relu',
            out_activation='sigmoid',   # sigmoid on the output; relu belongs in the hidden layers
            loss='binary_crossentropy',
            monitor='val_auc',
            mode='max',
            keras_metrics=lambda: ['accuracy', keras.metrics.AUC(name='auc')],
        )
    raise ValueError(f"task must be 'classification' or 'regression', got {task!r}")
