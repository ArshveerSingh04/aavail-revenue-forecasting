# import time,os,re,csv,sys,uuid,joblib
# from datetime import date
# from collections import defaultdict
# import numpy as np
# import pandas as pd
# from sklearn import svm
# from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
# from sklearn.ensemble import RandomForestRegressor
# from sklearn.metrics import mean_squared_error
# from sklearn.preprocessing import StandardScaler, OneHotEncoder
# from sklearn.pipeline import Pipeline

# from logger import update_predict_log, update_train_log
# from cslib import fetch_ts, engineer_features

# ## model specific variables (iterate the version and note with each change)
# MODEL_DIR = "models"
# MODEL_VERSION = 0.1
# MODEL_VERSION_NOTE = "supervised learing model for time-series"

# def _model_train(df,tag,test=False):
#     """
#     example funtion to train model
    
#     The 'test' flag when set to 'True':
#         (1) subsets the data and serializes a test version
#         (2) specifies that the use of the 'test' log file 

#     """


#     ## start timer for runtime
#     time_start = time.time()
    
#     X,y,dates = engineer_features(df)

#     if test:
#         n_samples = int(np.round(0.3 * X.shape[0]))
#         subset_indices = np.random.choice(np.arange(X.shape[0]),n_samples,
#                                           replace=False).astype(int)
#         mask = np.isin(np.arange(y.size), subset_indices)    
#         y=y[mask]
#         X=X[mask]
#         dates=dates[mask]
        
#     ## Perform a train-test split
#     ## Perform a chronological train-test split
#     split_index = int(len(X) * 0.75)

#     X_train = X.iloc[:split_index]
#     X_test = X.iloc[split_index:]

#     y_train = y.iloc[:split_index]
#     y_test = y.iloc[split_index:]

#     ## Time-series cross-validation
#     tscv = TimeSeriesSplit(n_splits=5)  
#      ## train a random forest model
#     param_grid_rf = {
#     'rf__criterion': ['squared_error', 'absolute_error'],
#     'rf__n_estimators': [10, 15, 20, 25]
# }

#     pipe_rf = Pipeline(steps=[('scaler', StandardScaler()),
#                               ('rf', RandomForestRegressor())])
    
#     grid = GridSearchCV(
#     pipe_rf,
#     param_grid=param_grid_rf,
#     cv=tscv,
#     n_jobs=-1,
#     scoring='neg_mean_squared_error'
# )
#     grid.fit(X_train, y_train)
#     y_pred = grid.predict(X_test)
#     eval_rmse =  round(np.sqrt(mean_squared_error(y_test,y_pred)))
    
#     ## retrain using all data
#     grid.fit(X, y)
#     model_name = re.sub("\.","_",str(MODEL_VERSION))
#     if test:
#         saved_model = os.path.join(MODEL_DIR,
#                                    "test-{}-{}.joblib".format(tag,model_name))
#         print("... saving test version of model: {}".format(saved_model))
#     else:
#         saved_model = os.path.join(MODEL_DIR,
#                                    "sl-{}-{}.joblib".format(tag,model_name))
#         print("... saving model: {}".format(saved_model))
        
#     joblib.dump(grid,saved_model)

#     m, s = divmod(time.time()-time_start, 60)
#     h, m = divmod(m, 60)
#     runtime = "%03d:%02d:%02d"%(h, m, s)

#     ## update log
#     update_train_log(
#     tag,
#     (str(dates[0]), str(dates[-1])),
#     {'rmse': eval_rmse},
#     runtime,
#     MODEL_VERSION,
#     MODEL_VERSION_NOTE,
#     test=test
# )

# def model_train(data_dir,test=False):
#     """
#     funtion to train model given a df
    
#     'mode' -  can be used to subset data essentially simulating a train
#     """
    
#     if not os.path.isdir(MODEL_DIR):
#         os.mkdir(MODEL_DIR)

#     if test:
#         print("... test flag on")
#         print("...... subseting data")
#         print("...... subseting countries")
        
#     ## fetch time-series formatted data
#     ts_data = fetch_ts(data_dir)

#     ## train a different model for each data sets
#     for country,df in ts_data.items():
        
#         if test and country not in ['all','united_kingdom']:
#             continue
        
#         _model_train(df,country,test=test)
    
# def model_load(prefix='sl',data_dir=None,training=True):
#     """
#     example funtion to load model
    
#     The prefix allows the loading of different models
#     """

#     if not data_dir:
#         data_dir = os.path.join("..","data","cs-train")
    
#     models = [f for f in os.listdir(os.path.join(".","models")) if re.search("sl",f)]

#     if len(models) == 0:
#         raise Exception("Models with prefix '{}' cannot be found did you train?".format(prefix))

#     all_models = {}
#     for model in models:
#         all_models[re.split("-",model)[1]] = joblib.load(os.path.join(".","models",model))

#     ## load data
#     ts_data = fetch_ts(data_dir)
#     all_data = {}
#     for country, df in ts_data.items():
#         X,y,dates = engineer_features(df,training=training)
#         dates = np.array([str(d) for d in dates])
#         all_data[country] = {"X":X,"y":y,"dates": dates}
        
#     return(all_data, all_models)

# def model_predict(country,year,month,day,all_models=None,test=False):
#     """
#     example funtion to predict from model
#     """

#     ## start timer for runtime
#     time_start = time.time()

#     ## load model if needed
#     if not all_models:
#         all_data,all_models = model_load(training=False)
    
#     ## input checks
#     if country not in all_models.keys():
#         raise Exception("ERROR (model_predict) - model for country '{}' could not be found".format(country))

#     for d in [year,month,day]:
#         if re.search("\D",d):
#             raise Exception("ERROR (model_predict) - invalid year, month or day")
    
#     ## load data
#     model = all_models[country]
#     data = all_data[country]

#     ## check date
#     target_date = "{}-{}-{}".format(year,str(month).zfill(2),str(day).zfill(2))
#     print(target_date)

#     if target_date not in data['dates']:
#         raise Exception("ERROR (model_predict) - date {} not in range {}-{}".format(target_date,
#                                                                                     data['dates'][0],
#                                                                                     data['dates'][-1]))
#     date_indx = np.where(data['dates'] == target_date)[0][0]
#     query = data['X'].iloc[[date_indx]]
    
#     ## sainty check
#     if data['dates'].shape[0] != data['X'].shape[0]:
#         raise Exception("ERROR (model_predict) - dimensions mismatch")

#     ## make prediction and gather data for log entry
#     y_pred = model.predict(query)
#     y_proba = None
#     if 'predict_proba' in dir(model) and 'probability' in dir(model):
#         if model.probability == True:
#             y_proba = model.predict_proba(query)


#     m, s = divmod(time.time()-time_start, 60)
#     h, m = divmod(m, 60)
#     runtime = "%03d:%02d:%02d"%(h, m, s)

#     ## update predict log
#     update_predict_log(country,y_pred,y_proba,target_date,
#                        runtime, MODEL_VERSION, test=test)
    
#     return({'y_pred':y_pred,'y_proba':y_proba})

# if __name__ == "__main__":

#     """
#     basic test procedure for model.py
#     """

#     ## train the model
#     print("TRAINING MODELS")
#     data_dir = os.path.join("..","data","cs-train")
#     model_train(data_dir,test=True)

#     ## load the model
#     print("LOADING MODELS")
#     all_data, all_models = model_load()
#     print("... models loaded: ",",".join(all_models.keys()))

#     ## test predict
#     country='all'
#     year='2018'
#     month='01'
#     day='05'
#     result = model_predict(country,year,month,day)
#     print(result)


import os
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from logger import update_predict_log, update_train_log
from cslib import fetch_ts, engineer_features


# Model-specific variables
MODEL_DIR = "models"
MODEL_VERSION = 0.1
MODEL_VERSION_NOTE = "Supervised learning model for time-series"

# Training data directory
DATA_DIR = os.path.join("..", "cs-train")


def _model_train(df, tag, test=False):
    """Train and save a Random Forest time-series model."""

    time_start = time.time()

    X, y, dates = engineer_features(df)

    # Preserve chronological order when creating a test subset
    if test:
        n_samples = int(np.round(0.3 * X.shape[0]))

        X = X.iloc[:n_samples].copy()
        y = y[:n_samples].copy()
        dates = dates[:n_samples]

    # Chronological train-test split
    split_index = int(len(X) * 0.75)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y[:split_index]
    y_test = y[split_index:]

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError(
            "Insufficient data for chronological train-test split."
        )

    # Time-series cross-validation
    tscv = TimeSeriesSplit(n_splits=5)

    # Random Forest parameter grid
    param_grid_rf = {
        "rf__criterion": ["squared_error", "absolute_error"],
        "rf__n_estimators": [10, 15, 20, 25]
    }

    pipe_rf = Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("rf", RandomForestRegressor(random_state=42))
    ])

    grid = GridSearchCV(
        pipe_rf,
        param_grid=param_grid_rf,
        cv=tscv,
        n_jobs=-1,
        scoring="neg_mean_squared_error"
    )

    # Train and evaluate
    grid.fit(X_train, y_train)

    y_pred = grid.predict(X_test)

    eval_rmse = round(
        np.sqrt(mean_squared_error(y_test, y_pred)),
        2
    )

    # Retrain using all available data
    grid.fit(X, y)

    # Save model
    model_name = str(MODEL_VERSION).replace(".", "_")

    if test:
        saved_model = os.path.join(
            MODEL_DIR,
            "test-{}-{}.joblib".format(tag, model_name)
        )
        print("... saving test version of model:", saved_model)

    else:
        saved_model = os.path.join(
            MODEL_DIR,
            "sl-{}-{}.joblib".format(tag, model_name)
        )
        print("... saving model:", saved_model)

    joblib.dump(grid, saved_model)

    # Calculate runtime
    elapsed = time.time() - time_start
    minutes, seconds = divmod(elapsed, 60)
    hours, minutes = divmod(minutes, 60)

    runtime = "%03d:%02d:%02d" % (
        hours, minutes, seconds
    )

    # Update training log
    update_train_log(
        tag,
        (str(dates[0]), str(dates[-1])),
        {"rmse": eval_rmse},
        runtime,
        MODEL_VERSION,
        MODEL_VERSION_NOTE,
        test=test
    )

    print("{} RMSE: {}".format(tag, eval_rmse))

    return eval_rmse


def model_train(data_dir, test=False):
    """Train a separate model for each available time series."""

    os.makedirs(MODEL_DIR, exist_ok=True)

    if test:
        print("... test flag on")
        print("...... using chronological data subset")
        print("...... training selected countries")

    ts_data = fetch_ts(data_dir)

    # Train a separate model for each country
    for country, df in ts_data.items():

        if test and country not in ["all", "united_kingdom"]:
            continue

        _model_train(df, country, test=test)


def model_load(prefix="sl", data_dir=None, training=True):
    """Load saved models and prepare their corresponding data."""

    if data_dir is None:
        data_dir = DATA_DIR

    if not os.path.isdir(MODEL_DIR):
        raise FileNotFoundError("Model directory does not exist.")

    # Find models matching the requested prefix
    model_files = os.listdir(MODEL_DIR)

    models = [
        f for f in model_files
        if f.startswith(prefix + "-") and f.endswith(".joblib")
    ]

    if len(models) == 0:
        raise FileNotFoundError(
            "Models with prefix '{}' cannot be found. Did you train?".format(
                prefix
            )
        )

    all_models = {}

    for model_file in models:
        country = model_file.split("-")[1]
        model_path = os.path.join(MODEL_DIR, model_file)
        all_models[country] = joblib.load(model_path)

    # Load corresponding time-series data
    ts_data = fetch_ts(data_dir)

    all_data = {}

    for country, df in ts_data.items():

        X, y, dates = engineer_features(
            df,
            training=training
        )

        dates = np.array([str(d) for d in dates])

        all_data[country] = {
            "X": X,
            "y": y,
            "dates": dates
        }

    return all_data, all_models


def model_predict(
    country,
    year,
    month,
    day,
    all_models=None,
    test=False,
    data_dir=None
):
    """Generate a prediction for a selected country and date."""

    time_start = time.time()

    if data_dir is None:
        data_dir = DATA_DIR

    # Load data and models
    all_data, loaded_models = model_load(
        prefix="test" if test else "sl",
        data_dir=data_dir,
        training=False
    )

    if all_models is None:
        all_models = loaded_models

    # Validate country
    if country not in all_models:
        raise ValueError(
            "Model for country '{}' could not be found.".format(country)
        )

    # Validate date inputs
    try:
        year = int(year)
        month = int(month)
        day = int(day)

        target_date = pd.Timestamp(
            year=year,
            month=month,
            day=day
        ).strftime("%Y-%m-%d")

    except (ValueError, TypeError):
        raise ValueError("Invalid year, month, or day.")

    # Retrieve model and corresponding data
    model = all_models[country]

    if country not in all_data:
        raise ValueError(
            "Time-series data for country '{}' could not be found.".format(
                country
            )
        )

    data = all_data[country]

    # Validate date availability
    if target_date not in data["dates"]:
        raise ValueError(
            "Date {} is not available. Available range: {} to {}".format(
                target_date,
                data["dates"][0],
                data["dates"][-1]
            )
        )

    # Retrieve feature row
    date_index = np.where(data["dates"] == target_date)[0][0]
    query = data["X"].iloc[[date_index]]

    # Sanity check
    if len(data["dates"]) != len(data["X"]):
        raise ValueError("Date and feature dimensions do not match.")

    # Generate prediction
    y_pred = model.predict(query)

    # Random Forest regression does not provide predict_proba
    y_proba = None

    # Calculate runtime
    elapsed = time.time() - time_start
    minutes, seconds = divmod(elapsed, 60)
    hours, minutes = divmod(minutes, 60)

    runtime = "%03d:%02d:%02d" % (
        hours, minutes, seconds
    )

    # Update prediction log
    update_predict_log(
        country,
        y_pred,
        y_proba,
        target_date,
        runtime,
        MODEL_VERSION,
        test=test
    )

    return {
        "y_pred": y_pred,
        "y_proba": y_proba
    }


if __name__ == "__main__":

    print("TRAINING MODELS")

    data_dir = DATA_DIR

    model_train(data_dir, test=True)

    print("\nLOADING MODELS")

    all_data, all_models = model_load(
        prefix="test",
        data_dir=data_dir,
        training=False
    )

    print("... models loaded:", ", ".join(all_models.keys()))

    print("\nTEST PREDICTION")

    result = model_predict(
        country="all",
        year="2018",
        month="01",
        day="05",
        all_models=all_models,
        test=True,
        data_dir=data_dir
    )

    print(result)
