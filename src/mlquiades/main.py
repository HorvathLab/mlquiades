import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import sys
import argparse
from utils import *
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

    if not os.path.isdir(output_dir):
        os.mkdir(output_dir)
        
    print('....... Reading in data ......................')
    df = pd.read_csv(data_dir + 'gex_palbociclib.csv')
    df2 = pd.read_csv(data_dir + 'isoforms_palbociclib.csv')
    df3 = pd.read_csv(data_dir + 'snv_var_counts_small_celllines.csv', sep='\t')
    df4 = pd.read_csv(data_dir + 'snv_ref_counts_small_celllines.csv', sep='\t')
    df3 = df3.rename(columns={'sample':'cell line'})
    df4 = df4.rename(columns={'sample':'cell line'})
    df3.columns = [x.lower() for x in df3.columns]
    df3.columns = [x if x=='cell line' else 'snv_var_' + str(x) for x in df3.columns]
    df4.columns = [x.lower() for x in df4.columns]
    df4.columns = [x if x=='cell line' else 'snv_ref_' + str(x) for x in df4.columns]

    srrs = pd.read_csv(data_dir + 'sraruntable.csv')
    srrs = srrs.rename(columns={'Run':'sample'})[['sample', 'cell_line']]
    srrs['cell_line'] = srrs['cell_line'].str.replace('-','')
        
    dict_srrs = dict(zip(srrs['sample'], srrs['cell_line']))
    df3['cell line'] = [dict_srrs[x] for x in df3['cell line']]
    df4['cell line'] = [dict_srrs[x] for x in df4['cell line']]

    df = df.merge(df2, how='inner', on=['cell line', 'ic50', 'auc', 'max_conc', 'label', 'tissue', 'her_neg_hr_pos'])
    df = df.merge(df3, how='left', on=['cell line'])
    df = df.merge(df4, how='left', on=['cell line'])
    
    encoder = OneHotEncoder(sparse_output=False).set_output(transform='pandas')
    encoded_cols = encoder.fit_transform(df[['tissue']])
    df = pd.concat([df, encoded_cols], axis=1)
    df['for_pearson_calculation'] = df['ic50']
    df = df.dropna(subset=['label']).drop(columns=['ic50', 'auc', 'max_conc'])

    print('....... Splitting and scaling data ...........')
    X_train_split, y_train, X_val_split, y_val_, X_test_split, y_test, pearson_train, metadata = split_data(output_dir=output_dir, df=df)
    feature_selections = ['palbociclib', 'palbociclib_cancer',] #pearson']
    datatypes_searchsymbols = [
        (['gex'], ['ensg', 'tissue_']),
        (['isoforms'], ['enst', 'tissue_']),
        (['snv'], ['snv_var', 'tissue_']),
        (['snv'], ['snv_ref', 'tissue_']),
        (['snv'], ['snv_var', 'snv_ref', 'tissue_']),
        (['gene_iso'], ['ensg', 'enst', 'tissue_']),
        (['gene_iso_snv'], ['snv', 'ensg', 'enst', 'tissue_'])]
    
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

            if not os.path.isdir(output_dir_feature):
                os.mkdir(output_dir_feature)
            if confusion:
                os.mkdir(output_dir_feature + '/confusion')
            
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
            for name, yp in ypreds.items():
                metadata_test[name + '_ypred'] = np.ravel(yp)

            evaluation_df = pd.concat([nn_hb, svmach, rf, ridge, svm_l1])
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
