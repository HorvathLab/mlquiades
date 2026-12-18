import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")
import gc
import sys
import gzip
import argparse
import keras
from utils import *
import tensorflow as tf
for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)
from sklearn.preprocessing import OneHotEncoder

print('....... Parsing arguments .......')

if not sys.warnoptions:
    import warnings
    warnings.simplefilter("ignore")

def params():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--a',
        type=str,
        action='store',
        dest='data_dir', 
        help='data directory (required)')
    parser.add_argument(
        '--b', 
        type=str,
        action='store',
        dest='output_folder_name',
        default='output',
        help='output folder name (optional)')
    parser.add_argument(
        '--d',
        type=bool,
        action='store',
        dest='confusion', 
        default=False,
        help='plot confusion matrices per tissue type')
    parser.add_argument(
        '--f',
        type=bool,
        action='store',
        dest='ros', 
        default=True,
        help='randomly oversample training data (optional)')
    parser.add_argument(
        '--g',
        type=int,
        action='store',
        dest='step_size_nodes',
        default=2,
        help='multiplier between consecutive node counts (log scale) in hyperparameter tuning for nn w/ hyperband (optional)')
    parser.add_argument(
        '--i',
        type=int,
        action='store',
        dest='min_nodes',
        default=16,
        help='minimum number of nodes in hyperparameter tuning for nn w/ hyperband (optional)')
    parser.add_argument(
        '--j',
        type=int,
        action='store',
        dest='max_nodes',
        default=512,
        help='maximum number of nodes in hyperparameter tuning for nn w/ hyperband (optional)')
    parser.add_argument(
        '--k',
        type=int,
        action='store',
        dest='factor',
        default=3,
        help='reduction factor for the number of models and epochs per bracket in nn w/ hyperband (optional)')
    parser.add_argument(
        '--l',
        type=int,
        action='store',
        dest='executions_per_trial',
        default=3,
        help='number of executions per trial in hyperparameter tuning for nn w/ hyperband (optional)')
    parser.add_argument(
        '--m',
        type=int,
        action='store',
        dest='patience',
        default=8,
        help='patience in early stopping for nn w/ hyperband (optional)')
    parser.add_argument(
        '--n',
        type=float,
        action='store',
        dest='min_delta',
        default=.001,
        help='minimum delta in early stopping for nn w/ hyperband (optional)')
    parser.add_argument(
        '--o',
        type=int,
        action='store',
        dest='epochs',
        default=100,
        help='maximum epochs per model in hyperparameter tuning for nn w/ hyperband (optional)')
    parser.add_argument(
        '--p',
        type=float,
        action='store',
        dest='learning_rate_min',
        default=1e-4,
        help='learning rate minimum in hyperparameter tuning for nn w/ hyperband (optional)')
    parser.add_argument(
        '--q',
        type=float,
        action='store',
        dest='learning_rate_max',
        default=1e-2,
        help='learning rate maximum in hyperparameter tuning for nn w/ hyperband (optional)')
    parser.add_argument(
        '--r',
        type=int,
        action='store',
        dest='max_layers',
        default=3,
        help='the maximum number of layers for the neural net hyperband parameter tuning (optional)')
    parser.add_argument(
        '--s',
        type=int,
        action='store',
        dest='hyperband_iterations',
        default=1,
        help='number of full hyperband iterations for nn w/ hyperband (optional)')
    parser.add_argument(
        '--t',
        type=str,
        action='store',
        dest='task',
        default='classification',
        help='options: regression or classification')

    return parser

def read_wide_table(path, sep='\t', dtype=np.float32, empty='0'):
    '''
    Reads a very wide table (one row per sample, up to millions of numeric
    columns) line by line into one float32 block. pd.read_csv needs hundreds
    of GB for the ~1.4M-column SNV ref-count table; this needs ~4 GB.
    Non-numeric columns (e.g. 'sample', 'cell line') are kept as strings.
    Empty cells are filled with `empty`. ASSUMPTION: an empty SNV cell means no
    reads at that site, so 0; SVM, RF and ridge cannot take NaN. Pass
    empty='nan' to keep them missing instead.
    '''
    opener = gzip.open if str(path).endswith('.gz') else open

    def is_text(v):
        if v == '':
            return False
        try:
            float(v)
            return False
        except ValueError:
            return True

    with opener(path, 'rt') as f:  # first pass: count rows, find text columns
        header = f.readline().rstrip('\r\n').split(sep)
        first = f.readline().rstrip('\r\n').split(sep)
        n_rows = 1 + sum(1 for line in f if line.strip())
    text_idx = [i for i, v in enumerate(first) if is_text(v)]
    text_set = set(text_idx)
    num_idx = np.array([i for i in range(len(header)) if i not in text_set])

    values = np.empty((n_rows, len(num_idx)), dtype=dtype)
    text_rows = []
    with opener(path, 'rt') as f:  # second pass: fill the preallocated block
        f.readline()
        r = 0
        for line in f:
            if not line.strip():
                continue
            parts = np.array(line.rstrip('\r\n').split(sep), dtype=object)
            text_rows.append(parts[text_idx].tolist())
            vals = parts[num_idx]
            vals[vals == ''] = empty
            values[r] = vals.astype(dtype)
            r += 1

    df = pd.DataFrame(values, columns=[header[i] for i in num_idx], copy=False)
    for j, i in enumerate(text_idx):  # put text columns back in their original positions
        df.insert(i, header[i], [row[j] for row in text_rows])
    return df

def norm_cell_line(names):
    '''Lower case, letters and digits only: 'HT-1080' -> 'ht1080', '23132/87' -> '2313287'.'''
    names = names.where(names.isna(), names.astype(str))  # keep missing names missing
    return names.str.lower().str.replace(r'[^a-z0-9]', '', regex=True)

def left_join_wide(df, snv):
    '''
    Same as df.merge(snv, how='left', on='cell line') followed by filling
    unmatched cell lines with 0, but one reindex instead of pandas copying the
    1.4M-column table several times. Falls back to merge if a cell line has
    more than one run in the SNV table.
    '''
    if snv['cell line'].duplicated().any():
        out = df.merge(snv, how='left', on=['cell line'])
        cols = [c for c in snv.columns if c != 'cell line']
        out[cols] = out[cols].fillna(0)
        return out
    snv = snv.set_index('cell line').reindex(df['cell line'], fill_value=0).reset_index(drop=True)
    return pd.concat([df.reset_index(drop=True), snv], axis=1)

def prep_snv(df, kind, dict_srrs):
    '''
    Maps SRR run IDs to cell line names and renames the SNV columns to
    <gene>_snv_<kind>_<chr>_<pos>_<ref>_<alt>. Putting the gene first lets the
    drug/COSMIC gene filters (which match on the text before the first '_')
    find SNV features; 'snv_var'/'snv_ref' are still in every name, so the
    search symbols below keep working.
    '''
    # the files carry their own 'cell line' column; drop it so renaming
    # 'sample' does not create a duplicate column
    df = df.drop(columns=['cell line'], errors='ignore')
    df = df.rename(columns={'sample': 'cell line'})
    df['cell line'] = [dict_srrs.get(x) for x in df['cell line']]
    # runs with no cell line in sraruntable cannot be matched to gex rows
    df = df[df['cell line'].notna()].reset_index(drop=True)
    df.columns = [c if c == 'cell line' else
                  c.lower().split('_', 1)[0] + f'_snv_{kind}_' + c.lower().split('_', 1)[1]
                  for c in df.columns]
    return df

def main():
    parser = params()
    args = parser.parse_args()
    data_dir = args.data_dir + '/'
    output_dir = args.output_folder_name
    confusion = args.confusion
    ros = args.ros
    step_size_nodes = args.step_size_nodes
    min_nodes = args.min_nodes
    max_nodes = args.max_nodes
    factor = args.factor
    executions_per_trial = args.executions_per_trial
    patience = args.patience
    min_delta = args.min_delta
    epochs = args.epochs
    learning_rate_min = args.learning_rate_min
    learning_rate_max = args.learning_rate_max
    confusion = args.confusion
    max_layers = args.max_layers
    task = args.task
    hyperband_iterations = args.hyperband_iterations
    drug_filename = 'palbociclib.txt'
    cosmic_genes_filename = 'cosmic_genes.tsv'
    # breast cell line annotations (cell line, er, pr, her, brca, subtype)
    breast_meta_path = data_dir + 'metda.tsv'

    if not os.path.isdir(output_dir):
        os.mkdir(output_dir)
        
    print('....... Reading in data ......................')
    df = pd.read_csv(data_dir + 'gex_palbociclib.csv')
    df2 = pd.read_csv(data_dir + 'isoforms_palbociclib.csv')
    srrs = pd.read_csv(data_dir + 'sraruntable.csv')
    srrs = srrs.rename(columns={'Run':'sample'})[['sample', 'cell_line']]
    # gex/isoform names are lower case letters and digits only (e.g. '2313287',
    # 'ht1080'); sraruntable has '23132/87', 'HT-1080'. Normalize to match.
    srrs['cell_line'] = norm_cell_line(srrs['cell_line'])
    dict_srrs = dict(zip(srrs['sample'], srrs['cell_line']))

    # df3 = prep_snv(read_wide_table(data_dir + 'snvs_palbociclib_directtargetonly.csv'), 'var', dict_srrs)
    # df4 = prep_snv(read_wide_table(data_dir + 'snv_ref_counts_small_celllines.csv'), 'ref', dict_srrs)

    df = df.merge(df2, how='inner', on=['cell line', 'ln_ic50', 'auc', 'max_conc', 'label', 'tissue', 'her_neg_hr_pos'])
    df['cell line'] = norm_cell_line(df['cell line']) 
    # n_snv = int(df['cell line'].isin(set(df3['cell line'])).sum())
    df = df.reset_index(drop=True)
    # same as a left merge on 'cell line' (cell lines are unique in the SNV
    # tables), but one reindex instead of pandas copying 1.4M columns.
    # Cell lines with no SNV data get 0, matching the empty-cell fill.
    # df = left_join_wide(df, df3)
    # df = left_join_wide(df, df4)
    del df2 #, df3 #, df4
    gc.collect()

    encoder = OneHotEncoder(sparse_output=False).set_output(transform='pandas')
    encoded_cols = encoder.fit_transform(df[['tissue']])
    df = pd.concat([df, encoded_cols], axis=1)
    df['for_pearson_calculation'] = df['ln_ic50']
    df = df.dropna(subset=['label', 'for_pearson_calculation']).drop(columns=['ln_ic50', 'auc', 'max_conc'])

    print('....... Splitting and scaling data ...........')
    X_train_split, y_train, X_val_split, y_val_, X_test_split, y_test, pearson_train, metadata = split_data(output_dir=output_dir, df=df, task=task)
    plot_breast_ic50(metadata, output_dir, brca_path=breast_meta_path)
    datatypes_searchsymbols = [
        (['gex_iso'], ['ensg', 'enst', 'tissue_']),
        (['gex'], ['ensg', 'tissue_']),
        (['iso'], ['enst', 'tissue_']),]
        # (['gex_iso_snv'], ['snv_var', 'ensg', 'enst', 'tissue_']),
        # (['iso_snv'], ['snv_var', 'enst', 'tissue_']),
        # (['snv'], ['snv_var', 'tissue_']),]
        # (['snv'], ['snv_ref', 'tissue_']),
        # (['snv'], ['snv_var', 'snv_ref', 'tissue_']),]
    
    for data_type, search_symbol in datatypes_searchsymbols:
        if data_type[0] in ('snv', 'snv_ref', 'snv_var'):
            feature_selections = ['drug', 'drug_cosmic']
        else:
            feature_selections = ['drug', 'drug_cosmic', 'pearson']
        for feature_select in feature_selections:
            output_dir_feature = output_dir + '/' + feature_select + '_' + data_type[0]
            X_train_ = X_train_split.iloc[:, X_train_split.columns.str.contains('|'.join(search_symbol))]
            X_val_ = X_val_split.iloc[:, X_val_split.columns.str.contains('|'.join(search_symbol))]
            X_test = X_test_split.iloc[:, X_test_split.columns.str.contains('|'.join(search_symbol))]

            os.makedirs(output_dir_feature, exist_ok=True)
            if confusion:
                os.makedirs(output_dir_feature + '/confusion', exist_ok=True)
            
            X_train_, X_val_, X_test = select_features(
                data_dir, X_train_, X_val_, X_test, pearson_train, feature_select,
                drug_genes_filename=drug_filename, cosmic_genes_filename=cosmic_genes_filename)
            X_train_, X_val_, X_test = scale_and_transform(X_train_, X_val_, X_test)
            
            metadata_train = metadata[metadata['train_val_test']=='train']
            metadata_test = metadata[metadata['train_val_test']=='test'].copy()
            
            X_train_breast = X_train_[metadata_train['tissue']=='breast', :]
            X_train_ = X_train_[metadata_train['tissue']!='breast', :]
            y_train_breast = y_train[metadata_train['tissue']=='breast']
            y_train_not_breast = y_train[metadata_train['tissue']!='breast']
            
            if task=='classification':
                if ros:
                    X_train_breast, y_train_breast = ros_run(X_train_breast, y_train_breast)
            
            X_train_ = np.concatenate((X_train_, X_train_breast), axis=0)
            y_train_ = pd.DataFrame(np.concatenate((y_train_not_breast, y_train_breast), axis=None), columns=['label'])
            
            print('....... Building and evaluating models .......')
            nn_hb,nn_ypred = neural_net_with_hyperband(
                X_train_, y_train_, X_val_, y_val_, X_test, y_test,
                step_size_nodes, min_nodes, max_nodes, factor, executions_per_trial,
                patience, min_delta, epochs, learning_rate_min, learning_rate_max, max_layers,
                metadata, output_dir=output_dir_feature, hyperband_iterations=hyperband_iterations, 
                plt_confusion=confusion, task=task)
            svmach,svm_ypred  = svm_model(X_train_, y_train_, X_test, y_test, output_dir=output_dir_feature,
                            metadata=metadata, X_val=X_val_, y_val=y_val_, task=task)
            rf,rf_ypred = random_forest(
                X_train_, y_train_, X_test, y_test, output_dir=output_dir_feature, metadata=metadata,
                X_val=X_val_, y_val=y_val_, plt_confusion=confusion, task=task)
            ridge,ridge_ypred = ridge_model(
                X_train_, y_train_, X_test, y_test, output_dir=output_dir_feature, metadata=metadata,
                X_val=X_val_, y_val=y_val_, plt_confusion=confusion, task=task)
            svm_l1,svm_l1_ypred = l1_svm(
                X_train_, y_train_, X_test, y_test, output_dir=output_dir_feature, metadata=metadata,
                X_val=X_val_, y_val=y_val_, plt_confusion=confusion, task=task)
            ypreds = {'nn_hb': nn_ypred, 'svm': svm_ypred, 'rf': rf_ypred,
                      'ridge': ridge_ypred,
                      ('svm_l1' if task == 'classification' else 'lasso'): svm_l1_ypred}

            model_dfs = [nn_hb, svmach, rf, ridge, svm_l1]
            # baseline: so that every score above has a reference point
            metadata_test_idx = metadata[
                metadata['train_val_test'] == 'test'].reset_index(drop=True)
            if task == 'regression':
                baseline, baseline_ypred = baseline_regression(
                    y_train_, X_test, y_test, metadata_test_idx)
                ypreds['baseline_mean'] = baseline_ypred
            else:
                baseline, baseline_ypred = baseline_classification(
                    y_train_, X_test, y_test, metadata_test_idx)
                ypreds['baseline_majority'] = baseline_ypred
            model_dfs.append(baseline)
            
            for name, yp in ypreds.items():
                metadata_test[name + '_ypred'] = np.ravel(yp)

            evaluation_df = pd.concat(model_dfs)
            tissues = tissue_order(metadata['tissue'])

            if task == 'classification':
                evaluation_df.columns = ['model', 'tissue', 'acc', 'rocauc', 'f1',
                    'n_correctly_predicted_sensitive_cell_lines',
                    'n_correctly_predicted_resistant_cell_lines']
            else:
                evaluation_df.columns = ['model', 'tissue', *REGRESSION_SCORES, 'n']
            evaluation_df['model'] = evaluation_df['model'].replace(MODEL_NAMES)
            evaluation_df.to_csv(output_dir_feature + '/evaluation_df.csv', index=False)
            metadata_test.to_csv(output_dir_feature + '/metadata_test.csv', index=False)

            if task == 'classification':
                plot_breast_predictions(metadata, metadata_test, output_dir_feature,
                                        feature_label=f'{feature_select}, {data_type[0]}',
                                        brca_path=breast_meta_path)
            else:
                plot_breast_regression(metadata, metadata_test, output_dir_feature,
                                       feature_label=f'{feature_select}, {data_type[0]}',
                                       brca_path=breast_meta_path)

            if task == 'classification':
                # plot_combined_rocauc(evaluation_df, feature_select, output_dir_feature, tissues=tissues)
                plot_combined_f1(evaluation_df, feature_select, output_dir_feature, tissues=tissues)
                plot_combined_acc(evaluation_df, feature_select, output_dir_feature, tissues=tissues)
            else:
                REG_METRICS = ['spearman', 'rmse']
                for m in REG_METRICS:
                    plot_combined_regression(evaluation_df, feature_select, output_dir_feature,
                                             metric=m, tissues=tissues)
                plot_pred_vs_true(y_test, ypreds, metadata_test['tissue'],
                                  output_dir_feature, feature_select)

            # free this iteration's arrays and keras models before the next one
            del X_train_, X_val_, X_test, X_train_breast
            keras.backend.clear_session()
            gc.collect()
        stitch_pngs(output_dir, data_type[0], metrics=PLOT_METRICS[task])

    print('....... Generating evaluation reports ........')
    comparison_plt(output_dir, metrics=PLOT_METRICS[task])
    stitch_pngs_breast_only(output_dir, metrics=PLOT_METRICS[task])
    
    if os.path.isfile(data_dir + 'orchid.txt'):
        f = open(data_dir + 'orchid.txt', 'r')
        file_contents = f.read()
        print(file_contents)
        f.close()

if __name__=='__main__': 
    main()
