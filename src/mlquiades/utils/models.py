import os
import gc
import json
import math
import keras
import shutil
import keras_tuner
from .task import *
import numpy as np
import pandas as pd
from scipy import stats
from .plotting import *
from keras import layers
from sklearn import svm
from sklearn import metrics
from sklearn.base import clone
from itertools import compress
from scipy.stats import loguniform, randint
from tensorflow.keras.layers import Dense
from sklearn.metrics import root_mean_squared_error
from sklearn.utils.multiclass import type_of_target
from sklearn.experimental import enable_halving_search_cv
from sklearn.metrics import auc, roc_curve, roc_auc_score
from sklearn.linear_model import Lasso, Ridge, RidgeClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import HalvingRandomSearchCV, KFold, StratifiedKFold

MIN_PER_CLASS = 3

def _corr(fn):
    def f(y_true, y_pred):
        y_true, y_pred = np.ravel(y_true), np.ravel(y_pred)
        if len(y_true) < 3 or np.std(y_true) == 0 or np.std(y_pred) == 0:
            return np.nan
        return fn(y_true, y_pred)[0]
    return f

REGRESSION_SCORES = {
    'spearman': _corr(stats.spearmanr),
    'rmse': lambda y, p: np.sqrt(metrics.mean_squared_error(y, p))}

from sklearn.metrics import make_scorer

MIN_STD_FRAC = 0.10

def regression_scorer(y_ref, min_std_frac=MIN_STD_FRAC):
    '''
    Selection score for the regression models: negative RMSE, with a guard
    against degenerate candidates.

    Tuning on Spearman selects for rank order only. Because a rank correlation
    is invariant to any monotone rescaling, it cannot see a model that orders
    the cell lines correctly but predicts them on the wrong scale: an
    under-regularized ridge whose worst prediction is -85, and a collapsed SVR
    that returns the training mean for every sample with noise in the third
    decimal, both score well on Spearman. RMSE sees both. Spearman is still
    reported by REGRESSION_SCORES, it is just no longer what the search
    optimizes.

    The guard rejects any candidate whose predictions vary less than
    min_std_frac of the target's own spread. That is not a model, it is a
    constant with noise on it, and `np.std(p) > 0` does not catch it.
    `y_ref` is the training target, so the threshold does not move with
    whatever fold is being scored.
    '''
    floor = min_std_frac * float(np.std(np.ravel(np.asarray(y_ref, dtype=float))))

    def score(y, p):
        p = np.ravel(np.asarray(p, dtype=float))
        if not np.all(np.isfinite(p)) or np.std(p) < floor:
            return -np.inf
        return -np.sqrt(metrics.mean_squared_error(y, p))

    return make_scorer(score)

def baseline_regression(y_train, X_test, y_test, metadata_test, name='baseline_mean'):
    '''
    The constant predictor: ignores X entirely and returns the mean of the
    training target for every test sample. Reported as one more row of
    evaluation_df so that every model's RMSE has a reference point -- a model
    that does not beat this row has extracted nothing from the features.
    Its spearman is NaN by construction, since a constant has no ranking.
    '''
    mean = float(np.ravel(np.asarray(y_train, dtype=float)).mean())
    return evaluate_regression(
        name, lambda X: np.full(X.shape[0], mean), X_test, y_test, metadata_test)

def _baseline_class_scores(y_true, majority):
    '''acc / rocauc / f1 / counts for a constant prediction, same columns as the models.'''
    y_true = pd.Series(np.ravel(np.asarray(y_true)))
    y_pred = np.full(len(y_true), majority)
    acc = metrics.accuracy_score(y_true, y_pred)
    # same guard the models use, so the rows are comparable tissue by tissue
    rocauc = roc_auc_score(y_true, y_pred) if has_enough_samples(y_true) else np.nan
    f1 = f1_resistant(y_true, y_pred)
    zeros, ones = counter(y_true, y_pred)
    return [acc, rocauc, f1, zeros, ones]

def baseline_classification(y_train, X_test, y_test, metadata_test, name='baseline_majority'):
    '''
    The majority-class predictor: ignores X and returns the most frequent
    training label for every test sample. The classification counterpart of
    baseline_regression, and needed for the same reason -- accuracy and F1 have
    no natural zero, so neither can be read without one.

    F1 is the sharp case here. f1_resistant scores the +1 class, which is the
    majority class, so a constant '+1' collects recall 1.0 and precision equal
    to the class prevalence: ~0.73 on the full test set and ~0.93 on a tissue
    as skewed as lymphoid. Those are the numbers a real model has to clear, and
    they are high enough to be mistaken for good scores.

    ROCAUC is the exception and is reported only for completeness: it is
    self-normalizing, so a constant scores 0.5 by construction wherever the
    tissue has both classes.
    '''
    y_tr = np.ravel(np.asarray(y_train))
    labels, counts = np.unique(y_tr, return_counts=True)
    majority = labels[int(np.argmax(counts))]

    y_true_all = y_test.reset_index(drop=True)
    if isinstance(y_true_all, pd.DataFrame):
        y_true_all = y_true_all['label']

    rows = []
    for tissue in metadata_test['tissue'].unique():
        mask = (metadata_test['tissue'] == tissue).to_numpy()
        if mask.sum() > 0:
            rows.append([name, tissue, *_baseline_class_scores(y_true_all[mask], majority)])
    rows.append([name, 'all_tissues', *_baseline_class_scores(y_true_all, majority)])
    return pd.DataFrame(rows), np.full(X_test.shape[0], majority)

def has_enough_samples(labels, min_per_class=MIN_PER_CLASS):
    '''
    True if the tissue has both classes in the testing dataset, with at least
    min_per_class samples each; otherwise ROCAUC is undefined or too noisy.
    '''
    counts = labels.value_counts()
    return len(counts) > 1 and counts.min() >= min_per_class


def hyperband_search(
        estimator, param_distributions, X_train, y_train, X_val=None, y_val=None,
        resource='n_samples', max_resource=None, min_resource=None, eta=3,
        scoring='roc_auc', random_state=0, n_jobs=-1):
    '''
    Hyperband tuning for sklearn estimators. Runs one successive halving bracket
    (HalvingRandomSearchCV) per Hyperband bracket, trading off the number of
    sampled configurations against the starting budget, and keeps the best
    configuration across all brackets. The budget is either the number of
    training samples ('n_samples') or an estimator parameter such as
    'n_estimators'. If a validation set is given, candidates are trained on the
    training data and scored on the validation data; otherwise 5-fold stratified
    CV on the training data is used. Returns the best estimator refit on the
    full training data, its params and its validation score.
    '''
    X_train = np.asarray(X_train)
    y_train = np.ravel(np.asarray(y_train))

    if X_val is None or y_val is None:
        raise ValueError('hyperband_search requires a validation set (X_val, y_val)')

    X_val = np.asarray(X_val)
    y_val = np.ravel(np.asarray(y_val))
    X = np.concatenate((X_train, X_val), axis=0)
    y = np.concatenate((y_train, y_val), axis=None)
    cv = [(np.arange(X_train.shape[0]), np.arange(X_train.shape[0], X.shape[0]))]
    
    if resource == 'n_samples':
        # halving subsamples the training indices of each split by
        # n_resources / X.shape[0], so the budget is expressed in terms of X
        max_resource = X.shape[0] if max_resource is None else min(max_resource, X.shape[0])
        min_resource = 20*2 if min_resource is None else min_resource
    else:
        max_resource = 500 if max_resource is None else max_resource
        min_resource = 10 if min_resource is None else min_resource
    min_resource = min(min_resource, max_resource)

    s_max = int(math.floor(math.log(max_resource / min_resource, eta) + 1e-9))
    best_score, best_params = -np.inf, None
    for s in range(s_max, -1, -1):
        n_candidates = int(math.ceil((s_max + 1) / (s + 1) * eta**s))
        r = max(int(max_resource * eta**(-s)), min_resource)
        search = HalvingRandomSearchCV(
            estimator, param_distributions, n_candidates=n_candidates, factor=eta,
            resource=resource, min_resources=r, max_resources=max_resource,
            cv=cv, scoring=scoring, refit=False, random_state=random_state + s,
            n_jobs=n_jobs)
        search.fit(X, y)
        # `or best_params is None`: the degeneracy guard in regression_scorer
        # scores a rejected candidate -inf, and -inf > -inf is False, so a
        # bracket in which every candidate collapsed would otherwise leave
        # best_params None and silently refit the estimator's defaults. A
        # printed val score of -inf means every candidate was rejected.
        if best_params is None or search.best_score_ > best_score:
            best_score, best_params = search.best_score_, search.best_params_

    best_model = clone(estimator)
    if best_params is not None:
        best_model.set_params(**best_params)
    if resource != 'n_samples':
        best_model.set_params(**{resource: max_resource})
    if 'n_jobs' in best_model.get_params():
        best_model.set_params(n_jobs=n_jobs)
    best_model.fit(X_train, y_train)

    return best_model, best_params, best_score

def f1_resistant(y_true, y_pred, nn=False):
    '''F1 for the resistant class (label 1). NN outputs are thresholded at 0.5.'''
    y_true = np.ravel(np.asarray(y_true))
    y_pred = np.ravel(np.asarray(y_pred))
    if nn:
        y_pred = (y_pred >= .5).astype(int)
    return metrics.f1_score(y_true, y_pred, pos_label=1, zero_division=0)

def predict_score(clf, X):
    '''
    Returns continuous scores for the positive class (probabilities if the
    model has them, otherwise decision function values) for ROCAUC.
    '''
    if hasattr(clf, 'predict_proba'):
        return clf.predict_proba(X)[:, list(clf.classes_).index(1)]
    return clf.decision_function(X)

def evaluate(
        y_test, y_pred, y_score):
    '''
    Evaluates y-label predictions for testing dataset. Accuracy is computed from
    the predicted labels, false positive rate, true positive rate and ROCAUC from
    the continuous scores. This is only for non-keras models.
    '''
    acc = metrics.accuracy_score(y_test, y_pred)
    fpr, tpr, thresholds = roc_curve(y_test, y_score)
    rocauc = roc_auc_score(y_test, y_score)

    return acc, rocauc.item(), fpr, tpr

def evaluate_keras(
        model, X_test, y_test, y_pred):
    '''
    Evaluates y-label predictions for testing dataset. Returns acc, false
    positive rate, true positive rate and ROCAUC values. This is only for keras
    models.
    '''
    acc = model.evaluate(X_test, y_test, return_dict=True)['accuracy']
    fpr, tpr, thresholds_keras = roc_curve(y_test, y_pred)
    rocauc = auc(fpr, tpr)
    
    return acc, rocauc, fpr, tpr

def counter(y_test, y_pred, nn=False):
    '''
    Count the number of correct 1s and 0s.
    '''
    y_test = y_test.to_numpy()
    y_pred = y_pred.flatten()
    if nn:
        y_pred = (y_pred>=.5).astype(int)
    counter = list(compress(y_test, np.equal(y_test, y_pred).tolist()))
    zeros = counter.count(0) + counter.count(-1) # count the number of correctly predicted sensitive samples
    ones = counter.count(1) # count the number of correctly predicted resistant samples
    
    return zeros, ones

def evaluate_regression(name, predict, X_test, y_test, metadata_test):
    '''
    Per-tissue and all-tissue regression scores. `predict` is any function that
    maps X to predictions, so the other models (and the neural net) can reuse it:
        evaluate_regression('nn_hb', lambda X: best_model.predict(X, verbose=0), ...)
    Rows are [model, tissue, *REGRESSION_SCORES, n_samples].
    '''
    def scores(y_true, y_pred):
        return [fn(y_true, y_pred) for fn in REGRESSION_SCORES.values()]

    y_true_all = y_test.reset_index(drop=True)['label']
    evaluation_df = []
    for tissue in metadata_test['tissue'].unique():
        mask = metadata_test['tissue'] == tissue
        X_test_tissue = X_test[mask]
        if X_test_tissue.shape[0] > 0:
            y_true = y_true_all[mask]
            y_pred = np.ravel(predict(X_test_tissue))
            evaluation_df.append([name, tissue, *scores(y_true, y_pred), len(y_true)])

    y_pred = np.ravel(predict(X_test))
    evaluation_df.append([name, 'all_tissues', *scores(y_true_all, y_pred), len(y_true_all)])
    return pd.DataFrame(evaluation_df), y_pred

class ClearHyperband(keras_tuner.Hyperband):
    '''
    Hyperband that frees the previous trial's models before building the next one.
    '''
    def run_trial(self, trial, *args, **kwargs):
        keras.backend.clear_session()
        gc.collect()
        return super().run_trial(trial, *args, **kwargs)

def neural_net_with_hyperband(
        X_train_ros, y_train_ros, X_val_, y_val_, X_test, y_test,
        step_size_nodes, min_nodes, max_nodes, factor, executions_per_trial,
        patience, min_delta, epochs, learning_rate_min, learning_rate_max,
        max_layers, metadata, output_dir, hyperband_iterations=1, random_state=0,
        plt_confusion=False, task='classification'):
    '''
    Builds hyperband-tuned neural net using keras, tuned on validation ROCAUC.
    epochs is the maximum number of epochs any one model is trained for, and
    factor is the reduction factor for the number of models and epochs per
    hyperband bracket. Nodes per layer are sampled on a log scale, with
    step_size_nodes as the multiplier between consecutive values. The best
    hyperparameters are refit on the randomly oversampled training data with
    early stopping on the validation data. Makes predictions on the testing
    dataset. Plots confusion matrix and ROCAUC plot.
    '''
    cfg = task_config(task)
    monitor, mode = cfg['monitor'], cfg['mode']
    def build_model(hp):
        model = keras.Sequential()
        l2 = hp.Float('l2', min_value=1e-6, max_value=1e-2, sampling='log')
        for i in range(hp.Int('n_layers', min_value=1, max_value=max_layers)):
            model.add(Dense(units=hp.Int('units__' + str(i), min_value=min_nodes,
                                         max_value=max_nodes, step=step_size_nodes, sampling='log'),
                            activation=cfg['hidden_activation'],
                            kernel_regularizer=keras.regularizers.L2(l2)))
            model.add(layers.Dropout(hp.Float('dropout__' + str(i), min_value=0.0,
                                              max_value=0.5, step=0.1)))
        model.add(layers.Dense(1, activation=cfg['out_activation']))
        learning_rate = hp.Float('learning_rt', min_value=learning_rate_min,
                                 max_value=learning_rate_max, sampling='log')
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                      loss=cfg['loss'],
                      metrics=cfg['keras_metrics']())
        return model

    keras.utils.set_random_seed(random_state)
    if task=='classification':
        # -1/1 labels -> 0/1; a continuous target must not be touched
        y_test = y_test.replace(-1, 0)
        y_train_ros = y_train_ros.replace(-1, 0)
        y_val_ = y_val_.replace(-1, 0)
    
    X_train_ros = np.asarray(X_train_ros, dtype=np.float32)
    X_val_ = np.asarray(X_val_, dtype=np.float32)
    X_test = np.asarray(X_test, dtype=np.float32)
    y_train_ros = y_train_ros.astype(np.float32)
    y_val_ = y_val_.astype(np.float32)
    
    tuner = ClearHyperband(hypermodel=build_model,
                           objective=keras_tuner.Objective(monitor, direction=mode),
                           max_epochs=epochs, factor=factor,
                           hyperband_iterations=hyperband_iterations,
                           executions_per_trial=executions_per_trial, seed=random_state,
                           overwrite=True, directory=output_dir, project_name='nn_hb')

    stop_early = keras.callbacks.EarlyStopping(monitor=monitor, mode=mode,
                                               patience=patience, min_delta=min_delta)
    # hyperband sets the number of epochs per trial itself, up to max_epochs
    tuner.search(X_train_ros, y_train_ros,
                 validation_data=(X_val_, y_val_), callbacks=[stop_early], verbose=0)
    best_hp = tuner.get_best_hyperparameters(num_trials=1)[0]
    print('nn best params:', best_hp.values)

    with open(os.path.join(output_dir, 'nn_hb_best_hp.json'), 'w') as f:
        json.dump(best_hp.values, f, indent=2)
    shutil.rmtree(os.path.join(output_dir, 'nn_hb'), ignore_errors=True)
    
    # the best trial may come from a bracket that stopped after only a few
    # epochs, so refit its hyperparameters for up to the full epoch budget
    best_model = tuner.hypermodel.build(best_hp)
    best_model.fit(X_train_ros, y_train_ros, validation_data=(X_val_, y_val_), epochs=epochs,
                   callbacks=[keras.callbacks.EarlyStopping(
                       monitor=monitor, mode=mode, patience=patience,
                       min_delta=min_delta, restore_best_weights=True)],
                   verbose=0)

    metadata_test = metadata[metadata['train_val_test'] == 'test'].reset_index(drop=True)

    if task == 'regression':
        result = evaluate_regression(
            'nn_hb', lambda X: best_model.predict(X, verbose=0), X_test, y_test, metadata_test)
        del tuner, best_model
        keras.backend.clear_session()
        gc.collect()
        return result
    
    evaluation_df = []
    for tissue in metadata_test['tissue'].unique():
        X_test_tissue = X_test[metadata_test['tissue'] == tissue]
        y_test_tissue = y_test.reset_index(drop=True)[metadata_test['tissue'] == tissue]
        metadata_tissue = metadata_test[metadata_test['tissue'] == tissue]
        if X_test_tissue.shape[0] > 0:
            y_pred = best_model.predict(X_test_tissue)
            if has_enough_samples(y_test_tissue['label']):
                acc, rocauc, fpr, tpr = evaluate_keras(
                    best_model, X_test_tissue, y_test_tissue['label'], y_pred)
                zeros, ones = counter(y_test_tissue['label'], y_pred, nn=True)
                f1 = f1_resistant(y_test_tissue['label'], y_pred, nn=True)
                if plt_confusion:
                    plot_confusion_matrix(
                        y_test_tissue['label'], y_pred, output_dir=output_dir,
                        model_name='nn_hb_' + tissue, nn=True)
                evaluation_df.append(['nn_hb', tissue, acc, rocauc, f1, zeros, ones])
            else:
                acc = best_model.evaluate(X_test_tissue, y_test_tissue, return_dict=True)['accuracy']
                zeros, ones = counter(y_test_tissue['label'], y_pred, nn=True)
                f1 = f1_resistant(y_test_tissue['label'], y_pred, nn=True)
                evaluation_df.append(['nn_hb', tissue, acc, np.nan, f1, zeros, ones])

    y_pred = best_model.predict(X_test)
    acc, rocauc, fpr, tpr = evaluate_keras(best_model, X_test, y_test['label'], y_pred)
    zeros, ones = counter(y_test['label'], y_pred, nn=True)
    f1 = f1_resistant(y_test['label'], y_pred, nn=True)
    evaluation_df.append(['nn_hb', 'all_tissues', acc, rocauc, f1, zeros, ones])

    if plt_confusion:
        plot_confusion_matrix(
            y_test['label'], y_pred, output_dir, model_name='nn_hb', nn=True)

    del tuner, best_model
    keras.backend.clear_session()
    gc.collect()
    return pd.DataFrame(evaluation_df), y_pred

def random_forest(
        X_train_ros, y_train_ros, X_test, y_test, output_dir,
        metadata, X_val=None, y_val=None, max_estimators=500, eta=3,
        random_state=0, plt_confusion=False, task='classification'):
    '''
    Builds hyperband-tuned random forest model, using the number of trees as
    the hyperband budget. ...
    '''
    param_distributions = {
        'max_depth': [2, 3, 5, 10, 20, None],
        'min_samples_split': randint(2, 11),
        'min_samples_leaf': randint(1, 5),
        'max_features': ['sqrt', 'log2', 0.1, 0.3, 0.5],
        'bootstrap': [True, False]}

    if task == 'classification':
        estimator, scoring = RandomForestClassifier(random_state=random_state), 'roc_auc'
        scoring_name = 'roc_auc'
        param_distributions['class_weight'] = [None, 'balanced']
    else:
        estimator = RandomForestRegressor(random_state=random_state)
        scoring, scoring_name = regression_scorer(y_train_ros), 'neg_rmse'

    clf, best_params, best_score = hyperband_search(
        estimator, param_distributions,
        X_train_ros, y_train_ros, X_val, y_val, resource='n_estimators',
        max_resource=max_estimators, eta=eta, random_state=random_state,
        scoring=scoring)
    print('rf best params:', best_params, f'val {scoring_name}:', best_score)

    metadata_test = metadata[metadata['train_val_test']=='test'].reset_index(drop=True)

    if task == 'regression':
        return evaluate_regression('rf', clf.predict, X_test, y_test, metadata_test)

    evaluation_df = []
    for tissue in metadata_test['tissue'].unique():
        X_test_tissue = X_test[metadata_test['tissue']==tissue]
        y_test_tissue = y_test.reset_index(drop=True)[metadata_test['tissue']==tissue]
        metadata_tissue = metadata_test[metadata_test['tissue']==tissue]
        if X_test_tissue.shape[0]>0:
            y_pred = clf.predict(X_test_tissue)         
            if has_enough_samples(y_test_tissue['label']):           
                acc, rocauc, fpr, tpr = evaluate(
                    y_test_tissue, y_pred, predict_score(clf, X_test_tissue))
                zeros, ones = counter(y_test_tissue['label'], y_pred)
                f1 = f1_resistant(y_test_tissue['label'], y_pred)
                if plt_confusion:
                    plot_confusion_matrix(
                        y_test_tissue['label'], y_pred, output_dir,
                        model_name='rf_' + tissue, nn=False)
                evaluation_df.append(['rf', tissue, acc, rocauc, f1, zeros, ones])
            else:
                acc = metrics.accuracy_score(y_test_tissue, y_pred)
                zeros, ones = counter(y_test_tissue['label'], y_pred)
                f1 = f1_resistant(y_test_tissue['label'], y_pred)
                evaluation_df.append(['rf', tissue, acc, np.nan, f1, zeros, ones])

    y_pred = clf.predict(X_test)
    
    acc, rocauc, fpr, tpr = evaluate(y_test, y_pred, predict_score(clf, X_test))
    zeros, ones = counter(y_test['label'], y_pred)
    f1 = f1_resistant(y_test['label'], y_pred)
    evaluation_df.append(['rf', 'all_tissues', acc, rocauc, f1, zeros, ones])
    
    if plt_confusion:
        plot_confusion_matrix(
            y_test['label'], y_pred, output_dir, model_name='rf', nn=False)
    
    return pd.DataFrame(evaluation_df), y_pred

def ridge_model(
        X_train_ros, y_train_ros, X_test, y_test, output_dir,
        metadata, X_val=None, y_val=None, eta=3, random_state=0, plt_confusion=False,
        task='classification'):
    '''
    Builds hyperband-tuned ridge model (RidgeClassifier or Ridge, depending on
    task), using the number of training samples as the hyperband budget. ...
    '''
    param_distributions = {
        'alpha': loguniform(1e-4, 1e4),
        'fit_intercept': [True, False]}

    if task == 'classification':
        estimator, scoring = RidgeClassifier(), 'roc_auc'
        scoring_name = 'roc_auc'
        param_distributions['class_weight'] = [None, 'balanced']
    else:
        estimator = Ridge()
        scoring, scoring_name = regression_scorer(y_train_ros), 'neg_rmse'

    clf, best_params, best_score = hyperband_search(
        estimator, param_distributions, X_train_ros, y_train_ros, X_val, y_val,
        resource='n_samples', eta=eta, random_state=random_state, scoring=scoring)
    print('ridge best params:', best_params, f'val {scoring_name}:', best_score)

    metadata_test = metadata[metadata['train_val_test']=='test'].reset_index(drop=True)

    if task == 'regression':
        return evaluate_regression('ridge_regression', clf.predict, X_test, y_test, metadata_test)

    evaluation_df = []
    for tissue in metadata_test['tissue'].unique():
        X_test_tissue = X_test[metadata_test['tissue']==tissue]
        y_test_tissue = y_test.reset_index(drop=True)[metadata_test['tissue']==tissue]
        metadata_tissue = metadata_test[metadata_test['tissue']==tissue]
        if X_test_tissue.shape[0]>0:
            y_pred = clf.predict(X_test_tissue)
            if has_enough_samples(y_test_tissue['label']):
                acc, rocauc, fpr, tpr = evaluate(
                    y_test_tissue, y_pred, predict_score(clf, X_test_tissue))
                zeros, ones = counter(y_test_tissue['label'], y_pred)
                f1 = f1_resistant(y_test_tissue['label'], y_pred)
                if plt_confusion:
                    plot_confusion_matrix(
                        y_test_tissue['label'], y_pred, output_dir,
                        model_name='ridge_classification_' + tissue, nn=False)
                evaluation_df.append(['ridge_classification', tissue, acc, rocauc, f1, zeros, ones])
            else:
                acc = metrics.accuracy_score(y_test_tissue, y_pred)
                zeros, ones = counter(y_test_tissue['label'], y_pred)
                f1 = f1_resistant(y_test_tissue['label'], y_pred)
                evaluation_df.append(['ridge_classification', tissue, acc, np.nan, f1, zeros, ones])

    y_pred = clf.predict(X_test)

    acc, rocauc, fpr, tpr = evaluate(y_test, y_pred, predict_score(clf, X_test))
    zeros, ones = counter(y_test['label'], y_pred)
    f1 = f1_resistant(y_test['label'], y_pred)
    evaluation_df.append(['ridge_classification', 'all_tissues', acc, rocauc, f1, zeros, ones])

    if plt_confusion:
        plot_confusion_matrix(
            y_test['label'], y_pred, output_dir, model_name='ridge_classification', nn=False)

    return pd.DataFrame(evaluation_df), y_pred

def svm_model(
    X_train, y_train, X_test, y_test, output_dir, metadata, X_val=None, y_val=None,
    eta=3, random_state=0, task='classification'):
    '''
    Builds hyperband-tuned svm, using the number of training samples as the
    hyperband budget.
    '''
    param_distributions = {
        'C': loguniform(1e-3, 1e3),
        'gamma': loguniform(1e-5, 1e1),
        'kernel': ['rbf', 'linear']}
    
    if task == 'classification':
        estimator, scoring = svm.SVC(), 'roc_auc'
        scoring_name = 'roc_auc'
        param_distributions['class_weight'] = [None, 'balanced']
    else:
        estimator = svm.SVR()
        scoring, scoring_name = regression_scorer(y_train), 'neg_rmse'
        param_distributions['epsilon'] = loguniform(1e-3, 1e0)

    clf, best_params, best_score = hyperband_search(
        estimator, param_distributions, X_train, y_train, X_val, y_val,
        resource='n_samples', eta=eta, random_state=random_state, scoring=scoring)
    print('svm best params:', best_params, f'val {scoring_name}:', best_score)

    metadata_test = metadata[metadata['train_val_test']=='test'].reset_index(drop=True)

    if task == 'regression':
        return evaluate_regression('svm', clf.predict, X_test, y_test, metadata_test)
        
    evaluation_df = []
    for tissue in metadata_test['tissue'].unique():
        X_test_tissue = X_test[metadata_test['tissue']==tissue]
        y_test_tissue = y_test.reset_index(drop=True)[metadata_test['tissue']==tissue]
        metadata_tissue = metadata_test[metadata_test['tissue']==tissue]
        if X_test_tissue.shape[0]>0:
            y_pred = clf.predict(X_test_tissue)
            if has_enough_samples(y_test_tissue['label']):
                acc, rocauc, fpr, tpr = evaluate(
                    y_test_tissue, y_pred, predict_score(clf, X_test_tissue))
                zeros, ones = counter(y_test_tissue['label'], y_pred)
                f1 = f1_resistant(y_test_tissue['label'], y_pred)
                # if plt_confusion:
                #     plot_confusion_matrix(y_test_tissue['label'], y_pred, output_dir,
                #                           feature_selection,
                #                         model_name='elastic_net_' + tissue, nn=False)
                # if plt_rocauc:
                #     plot_rocauc(fpr, tpr, output_dir, feature_selection, model_name='ridge_'
                #                 + tissue)
                evaluation_df.append(['svm', tissue, acc, rocauc, f1, zeros, ones])
            else:
                acc = metrics.accuracy_score(y_test_tissue, y_pred)
                zeros, ones = counter(y_test_tissue['label'], y_pred)
                f1 = f1_resistant(y_test_tissue['label'], y_pred)
                evaluation_df.append(['svm', tissue, acc, np.nan, f1, zeros, ones])

    y_pred = clf.predict(X_test)
    
    acc, rocauc, fpr, tpr = evaluate(y_test, y_pred, predict_score(clf, X_test))
    zeros, ones = counter(y_test['label'], y_pred)
    f1 = f1_resistant(y_test['label'], y_pred)
    evaluation_df.append(['svm', 'all_tissues', acc, rocauc, f1, zeros, ones])

    return pd.DataFrame(evaluation_df), y_pred

def l1_svm(
        X_train, y_train, X_test, y_test, output_dir, metadata, X_val=None, y_val=None,
        eta=3, random_state=0, plt_confusion=False, task='classification'):
    '''
    Builds a hyperband-tuned sparse linear model using the number of training
    samples as the hyperband budget: an L1-penalized LinearSVC for
    classification, or Lasso for regression (LinearSVR has no L1 penalty).
    The number of nonzero feature weights is printed.
    '''
    if task == 'classification':
        name, scoring = 'svm_l1', 'roc_auc'
        scoring_name = 'roc_auc'
        estimator = svm.LinearSVC(penalty='l1', loss='squared_hinge', dual=False, max_iter=5000)
        param_distributions = {
            'C': loguniform(1e-3, 1e2),
            'class_weight': [None, 'balanced']}
    else:
        name = 'lasso'
        scoring, scoring_name = regression_scorer(y_train), 'neg_rmse'
        estimator = Lasso(max_iter=5000, random_state=random_state)
        param_distributions = {'alpha': loguniform(1e-4, 1e1)}

    clf, best_params, best_score = hyperband_search(
        estimator, param_distributions, X_train, y_train, X_val, y_val,
        resource='n_samples', eta=eta, random_state=random_state, scoring=scoring)
    coef = np.atleast_2d(clf.coef_)
    print(f'{name} best params:', best_params, f'val {scoring_name}:', best_score,
          'nonzero features:', int(np.count_nonzero(coef)), '/', coef.shape[1])

    metadata_test = metadata[metadata['train_val_test']=='test'].reset_index(drop=True)

    if task == 'regression':
        return evaluate_regression(name, clf.predict, X_test, y_test, metadata_test)

    evaluation_df = []
    for tissue in metadata_test['tissue'].unique():
        X_test_tissue = X_test[metadata_test['tissue']==tissue]
        y_test_tissue = y_test.reset_index(drop=True)[metadata_test['tissue']==tissue]
        if X_test_tissue.shape[0]>0:
            y_pred = clf.predict(X_test_tissue)
            if has_enough_samples(y_test_tissue['label']):
                acc, rocauc, fpr, tpr = evaluate(
                    y_test_tissue, y_pred, predict_score(clf, X_test_tissue))
                zeros, ones = counter(y_test_tissue['label'], y_pred)
                f1 = f1_resistant(y_test_tissue['label'], y_pred)
                if plt_confusion:
                    plot_confusion_matrix(
                        y_test_tissue['label'], y_pred, output_dir,
                        model_name='svm_l1_' + tissue, nn=False)
                evaluation_df.append(['svm_l1', tissue, acc, rocauc, f1, zeros, ones])
            else:
                acc = metrics.accuracy_score(y_test_tissue, y_pred)
                zeros, ones = counter(y_test_tissue['label'], y_pred)
                f1 = f1_resistant(y_test_tissue['label'], y_pred)
                evaluation_df.append(['svm_l1', tissue, acc, np.nan, f1, zeros, ones])

    y_pred = clf.predict(X_test)

    acc, rocauc, fpr, tpr = evaluate(y_test, y_pred, predict_score(clf, X_test))
    zeros, ones = counter(y_test['label'], y_pred)
    f1 = f1_resistant(y_test['label'], y_pred)
    evaluation_df.append(['svm_l1', 'all_tissues', acc, rocauc, f1, zeros, ones])

    if plt_confusion:
        plot_confusion_matrix(
            y_test['label'], y_pred, output_dir, model_name='svm_l1', nn=False)

    return pd.DataFrame(evaluation_df), y_pred