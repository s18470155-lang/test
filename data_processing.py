"""
数据预处理模块
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

def load_and_preprocess_data():
    """
    加载并预处理数据
    """
    try:
        train_df = pd.read_excel("churn-bigml-80.xlsx")
        test_df = pd.read_excel("churn-bigml-20.xlsx")
    except FileNotFoundError:
        # 如果文件不存在，尝试其他可能的扩展名
        try:
            train_df = pd.read_excel("churn-bigml-80.xls")
            test_df = pd.read_excel("churn-bigml-20.xls")
        except FileNotFoundError:
            print("错误：找不到数据文件")
            print("请确保以下文件存在于当前目录：")
            print("  - churn-bigml-80.xlsx 或 churn-bigml-80.xls")
            print("  - churn-bigml-20.xlsx 或 churn-bigml-20.xls")
            raise

    print(f"训练集大小: {train_df.shape}")
    print(f"测试集大小: {test_df.shape}")

    # 检查数据列名
    print("训练集列名:", train_df.columns.tolist())
    print("测试集列名:", test_df.columns.tolist())

    # 检查目标变量名称（可能的大小写问题）
    target_column = None
    for col in train_df.columns:
        if col.lower() == 'churn':
            target_column = col
            break

    if target_column is None:
        print("警告：未找到'Churn'列，使用最后一列作为目标变量")
        target_column = train_df.columns[-1]

    print(f"使用目标变量列: {target_column}")

    # 分离特征和目标变量
    X_train = train_df.drop(target_column, axis=1)
    y_train = train_df[target_column]
    X_test = test_df.drop(target_column, axis=1)
    y_test = test_df[target_column]

    # 预处理
    X_train_processed, X_test_processed, preprocessor, feature_names = preprocess_features(X_train, X_test)
    y_train_processed, y_test_processed = preprocess_target(y_train, y_test)

    return (X_train_processed, y_train_processed,
            X_test_processed, y_test_processed,
            feature_names, preprocessor)

def preprocess_features(X_train, X_test):
    """
    预处理特征
    """
    # 定义数值型和类别型特征
    numeric_features = ['Account length', 'Area code', 'Number vmail messages',
                       'Total day minutes', 'Total day calls', 'Total day charge',
                       'Total eve minutes', 'Total eve calls', 'Total eve charge',
                       'Total night minutes', 'Total night calls', 'Total night charge',
                       'Total intl minutes', 'Total intl calls', 'Total intl charge',
                       'Customer service calls']

    categorical_features = ['State', 'International plan', 'Voice mail plan']

    # 检查实际存在的列
    actual_numeric_features = [col for col in numeric_features if col in X_train.columns]
    actual_categorical_features = [col for col in categorical_features if col in X_train.columns]

    print(f"数值特征: {actual_numeric_features}")
    print(f"类别特征: {actual_categorical_features}")

    # 创建预处理管道
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # 对于类别特征，使用自定义处理
    from sklearn.preprocessing import OneHotEncoder

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, actual_numeric_features),
            ('cat', categorical_transformer, actual_categorical_features)
        ])

    # 应用预处理
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # 获取特征名称
    feature_names = get_feature_names(preprocessor, actual_numeric_features, actual_categorical_features)

    return X_train_processed, X_test_processed, preprocessor, feature_names

def get_feature_names(preprocessor, numeric_features, categorical_features):
    """
    获取预处理后的特征名称
    """
    feature_names = numeric_features.copy()

    # 获取one-hot编码后的特征名称
    categorical_transformer = preprocessor.named_transformers_['cat']
    onehot_encoder = categorical_transformer.named_steps['onehot']

    # 获取类别特征的one-hot编码名称
    if hasattr(onehot_encoder, 'get_feature_names_out'):
        cat_features = onehot_encoder.get_feature_names_out(categorical_features)
        feature_names.extend(cat_features)
    else:
        # 备用方法：手动生成特征名称
        for i, col in enumerate(categorical_features):
            # 这里需要知道每个类别特征有多少个唯一值
            # 简化处理，使用通用名称
            feature_names.append(f"{col}_encoded_{i}")

    print(f"总特征数量: {len(feature_names)}")
    return feature_names

def preprocess_target(y_train, y_test):
    """
    预处理目标变量
    """
    # 检查目标变量的唯一值
    print(f"目标变量唯一值 - 训练集: {y_train.unique()}")
    print(f"目标变量唯一值 - 测试集: {y_test.unique()}")

    le = LabelEncoder()
    y_train_processed = le.fit_transform(y_train)
    y_test_processed = le.transform(y_test)

    # 打印编码映射
    if hasattr(le, 'classes_'):
        print(f"目标变量编码映射: {dict(zip(le.classes_, range(len(le.classes_))))}")

    print(f"目标变量分布 - 训练集: {pd.Series(y_train_processed).value_counts().to_dict()}")
    print(f"目标变量分布 - 测试集: {pd.Series(y_test_processed).value_counts().to_dict()}")

    return y_train_processed, y_test_processed