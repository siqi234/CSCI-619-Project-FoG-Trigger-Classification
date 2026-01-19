import os
import pandas as pd
from os import path


# CONFIG
SCENE_NAME = ['0813_Campus', '0912_Mall', '1009_Beach']

SCENE_DIR = f'FoG_Detection_Dataset/FoG_Detection_Dataset/{SCENE_NAME[1]}'  # update index to change scene
IMG_DIR = 'raw_images'  # update index to change scene
LABEL_CSV = 'labels.csv' # update index to change scene

LABEL_COLS = ['floor_pattern_changes',
              'tight_turn',
              'dual_tasking',
              'narrow_passage',
              'distraction']

DATA_TYPE = ['train', 'test'] # dataset_type values



# FUNCTIONS

## Create data csv for each scene with complete paths
def create_csv_for_each_scene(df, output_csv):
    """
    Create a CSV file for training and testing data.

    Args:
        df (pd.DataFrame): DataFrame containing the data.
        output_csv (str): Path to save the output CSV file.
    """

    train_df = df[df['dataset_type'] == 'train'].copy()
    test_df = df[df['dataset_type'] == 'test'].copy()

    train_df['image_name'] = SCENE_DIR + '/' + IMG_DIR + '/' + train_df['image_name']
    test_df['image_name']  = SCENE_DIR + '/' + IMG_DIR + '/' + test_df['image_name']

    train_df.rename(columns={"image_name": "image_path"}, inplace=True)
    test_df.rename(columns={"image_name": "image_path"}, inplace=True)

    train_df.to_csv(f'{SCENE_DIR}/train_{output_csv}', index=False)
    test_df.to_csv(f'{SCENE_DIR}/test_{output_csv}', index=False)

    print(f"Train CSV saved to: {SCENE_DIR}/train_labels.csv")
    print(f"Test CSV saved to: {SCENE_DIR}/train_labels.csv")

## create data csv for total scene with complete paths
def create_total_csv(output_path, data_type):
    """
    Create a CSV file for training and testing data combining all scences

    Args:
        output_csv (str): Path to save the output CSV file.
        data_type: train/test
    """
    campus_df = pd.read_csv(f'FoG_Detection_Dataset/FoG_Detection_Dataset/{SCENE_NAME[0]}/{data_type}_labels.csv')
    mall_df   = pd.read_csv(f'FoG_Detection_Dataset/FoG_Detection_Dataset/{SCENE_NAME[1]}/{data_type}_labels.csv')
    beach_df  = pd.read_csv(f'FoG_Detection_Dataset/FoG_Detection_Dataset/{SCENE_NAME[2]}/{data_type}_labels.csv')

    train_df = pd.concat([campus_df, mall_df, beach_df], ignore_index=True)
    train_df.to_csv(output_path, index=False)

    print(f'Total {data_type} data saved to: {output_path}')
    print("Total rows:", len(train_df))



## Check if image exists
def check_image(df):
    """
    Check if images is existed in the folder
    """

    find_status = []

    for idx, row in df.iterrows():
        img = row['image_path']
        if os.path.exists(img):
            find_status.append(1)
        else:
            find_status.append(1)

    df['FOUND'] = find_status

    total_missing = df['FOUND'].value_counts().get(0, 0)
    print(f"Total images: {len(df)}")
    print(f"Found: {len(df) - total_missing}")
    print(f"Missing: {total_missing}")



# Main
if __name__ == "__main__":

    # df = pd.read_csv(path.join(SCENE_DIR, LABEL_CSV))
    # create_csv_for_each_scene(df, 'labels.csv')

    df_check = pd.read_csv(f'{SCENE_DIR}/test_labels.csv')
    check_image(df_check)

    # Merge three scene to one file
    create_total_csv(f'FoG_Detection_Dataset/FoG_Detection_Dataset/all_{DATA_TYPE[0]}.csv', DATA_TYPE[0])
    create_total_csv(f'FoG_Detection_Dataset/FoG_Detection_Dataset/all_{DATA_TYPE[1]}.csv', DATA_TYPE[1])




