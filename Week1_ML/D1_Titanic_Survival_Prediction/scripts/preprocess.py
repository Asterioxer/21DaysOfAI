import os
import re
import pandas as pd

ROOT_DIR = r"C:/Users/SOHAM/Desktop/21DaysOfAI/Week1_ML/D1_Titanic_Survival_Prediction"

def extract_title(name):
    match = re.search(r' ([A-Za-z]+)\.', name)
    return match.group(1) if match else "Unknown"

def extract_cabin_letter(cabin):
    if pd.isnull(cabin) or not isinstance(cabin, str) or len(cabin) == 0:
        return 'Unknown'
    return cabin[0]  # Just the deck letter

def preprocess(df, is_train=True):
    df['Title'] = df['Name'].apply(extract_title)
    title_mapping = {'Mr': 1, 'Miss': 2, 'Mrs': 3, 'Master': 4}
    df['Title'] = df['Title'].apply(lambda t: title_mapping.get(t, 5))

    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['CabinLetter'] = df['Cabin'].apply(extract_cabin_letter)

    # Fill missing values
    df.loc[:, 'Age'] = df['Age'].fillna(df['Age'].median())
    if 'Fare' in df.columns:
        df.loc[:, 'Fare'] = df['Fare'].fillna(df['Fare'].median())
    df.loc[:, 'Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

    # Encode categorical and one-hot
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
    embarked_dummies = pd.get_dummies(df['Embarked'], prefix='Embarked')
    cabin_dummies = pd.get_dummies(df['CabinLetter'], prefix='Cabin')
    df = pd.concat([df, embarked_dummies, cabin_dummies], axis=1)

    # Family size binning
    bins = [0, 1, 4, 10]
    labels = ['Alone', 'SmallFamily', 'LargeFamily']
    df['FamilySizeBin'] = pd.cut(df['FamilySize'], bins=bins, labels=labels)
    family_dummies = pd.get_dummies(df['FamilySizeBin'], prefix='FamilySize')
    df = pd.concat([df, family_dummies], axis=1)

    # Drop unused columns
    drop_cols = ['PassengerId', 'Name', 'Ticket', 'Cabin', 'Embarked', 'SibSp', 'Parch', 'CabinLetter', 'FamilySizeBin']
    df.drop(columns=drop_cols, inplace=True, errors='ignore')

    if is_train:
        X = df.drop('Survived', axis=1)
        y = df['Survived']
        return X, y
    else:
        return df

def main():
    data_dir = os.path.join(ROOT_DIR, 'data')
    train = pd.read_csv(os.path.join(data_dir, 'train.csv'))
    test = pd.read_csv(os.path.join(data_dir, 'test.csv'))

    X_train, y_train = preprocess(train, is_train=True)
    X_test = preprocess(test, is_train=False)

    X_train.to_csv(os.path.join(data_dir, 'processed_train.csv'), index=False)
    y_train.to_csv(os.path.join(data_dir, 'processed_y_train.csv'), index=False)
    X_test.to_csv(os.path.join(data_dir, 'processed_test.csv'), index=False)

if __name__ == '__main__':
    main()
