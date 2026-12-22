#!/bin/bash

# Base directory
BASE_DIR="ml_datasets"
mkdir -p "$BASE_DIR/01_numerical_regression"
mkdir -p "$BASE_DIR/02_mixed_reg_or_clf"
mkdir -p "$BASE_DIR/03_mixed_classification"

# Helper function to download and extract UCI zip files
download_uci() {
    local id=$1
    local name=$2
    local folder=$3
    local target_dir="$BASE_DIR/$folder/$name"
    local zip_file="/tmp/${name}.zip"
    local url="https://archive.ics.uci.edu/static/public/${id}/${name}.zip"

    echo "[UCI] Downloading $name..."
    mkdir -p "$target_dir"
    if curl -sSLf "$url" -o "$zip_file"; then
        unzip -oq "$zip_file" -d "$target_dir"
        rm -f "$zip_file"
        # Extract any nested zip files if present
        find "$target_dir" -name "*.zip" -exec unzip -oq {} -d "$target_dir" \;
    else
        echo "  -> Warning: Failed to download $name from $url"
    fi
}

# Helper function to download direct CSV files
download_csv() {
    local url=$1
    local filename=$2
    local folder=$3
    echo "[CSV] Downloading $filename..."
    curl -sSLf "$url" -o "$BASE_DIR/$folder/$filename" || echo "  -> Warning: Failed $filename"
}

echo "=== 1. Pure Numerical + Continuous Target ==="
download_uci 165 "concrete+compressive+strength" "01_numerical_regression"
download_uci 242 "energy+efficiency" "01_numerical_regression"
download_uci 291 "airfoil+self+noise" "01_numerical_regression"
download_uci 294 "combined+cycle+power+plant" "01_numerical_regression"
download_uci 186 "wine+quality" "01_numerical_regression"
download_uci 464 "superconductivty+data" "01_numerical_regression"
download_uci 189 "parkinsons+telemonitoring" "01_numerical_regression"
download_csv "https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv" "boston_housing.csv" "01_numerical_regression"

# Export scikit-learn built-in datasets (California Housing & Diabetes)
python3 -c "
from sklearn.datasets import fetch_california_housing, load_diabetes
fetch_california_housing(as_frame=True).frame.to_csv('$BASE_DIR/01_numerical_regression/california_housing.csv', index=False)
load_diabetes(as_frame=True).frame.to_csv('$BASE_DIR/01_numerical_regression/diabetes_progression.csv', index=False)
print('[SKLEARN] Exported California Housing & Diabetes Progression')
"

echo "=== 2. Numerical/Mixed + Continuous or Classification Target ==="
download_uci 320 "student+performance" "02_mixed_reg_or_clf"
download_uci 1 "abalone" "02_mixed_reg_or_clf"
download_uci 275 "bike+sharing+dataset" "02_mixed_reg_or_clf"
download_uci 9 "auto+mpg" "02_mixed_reg_or_clf"
download_uci 555 "apartment+for+rent+classified" "02_mixed_reg_or_clf"
download_uci 162 "forest+fires" "02_mixed_reg_or_clf"
download_uci 560 "seoul+bike+sharing+demand" "02_mixed_reg_or_clf"
download_uci 183 "communities+and+crime" "02_mixed_reg_or_clf"
download_csv "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv" "medical_insurance.csv" "02_mixed_reg_or_clf"
download_csv "https://raw.githubusercontent.com/selva86/datasets/master/AmesHousing.csv" "ames_housing.csv" "02_mixed_reg_or_clf"

echo "=== 3. Numerical/Mixed + Classification Target ==="
download_uci 2 "adult" "03_mixed_classification"
download_uci 222 "bank+marketing" "03_mixed_classification"
download_uci 45 "heart+disease" "03_mixed_classification"
download_uci 17 "breast+cancer+wisconsin+diagnostic" "03_mixed_classification"
download_uci 53 "iris" "03_mixed_classification"
download_uci 144 "statlog+german+credit+data" "03_mixed_classification"
download_uci 94 "spambase" "03_mixed_classification"
download_uci 697 "predict+students+dropout+and+academic+success" "03_mixed_classification"
download_csv "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv" "titanic.csv" "03_mixed_classification"
download_csv "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv" "pima_indians_diabetes.csv" "03_mixed_classification"

echo "=== Done! All datasets saved in ./$BASE_DIR ==="
