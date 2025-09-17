"""
Airflow DAG for versioned ML pipeline: retrain, build, push, deploy, and rollback.

# Ensure these packages are installed in your Airflow environment:
# pip install joblib pandas scikit-learn
"""
from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator
from airflow.utils.dates import days_ago
import os
import glob
import shutil
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score

def get_latest_version():
    models = glob.glob("model_v*.pkl")
    versions = [int(f.split("_v")[-1].split(".pkl")[0]) for f in models if "_v" in f]
    return max(versions) if versions else 1

def evaluate_new_model(**kwargs):
    # Evaluate new model and compare with previous
    latest_version = get_latest_version()
    prev_version = latest_version - 1
    if prev_version < 1:
        return True  # No rollback needed
    new_model = joblib.load(f"model_v{latest_version}.pkl")
    prev_model = joblib.load(f"model_v{prev_version}.pkl")
    df = pd.read_csv("data/iris.csv")
    X, y = df.iloc[:, :-1], df['target']
    new_acc = accuracy_score(y, new_model.predict(X))
    prev_acc = accuracy_score(y, prev_model.predict(X))
    if new_acc < prev_acc:
        # Rollback: copy previous model over new model
        shutil.copy(f"model_v{prev_version}.pkl", f"model_v{latest_version}.pkl")
        return False
    return True

def notify(**kwargs):
    print("DAG completed. Check logs for details.")

def build_push_deploy(version):
    # Build, push, and deploy using bash commands
    os.system(f"docker build -f Dockerfile.train -t $DOCKER_USER/ml-train:v{version} .")
    os.system(f"docker push $DOCKER_USER/ml-train:v{version}")
    os.system(f"docker build -f Dockerfile.serve --build-arg MODEL_FILE=model_v{version}.pkl -t $DOCKER_USER/ml-api:v{version} .")
    os.system(f"docker push $DOCKER_USER/ml-api:v{version}")
    # Optionally deploy container (example)
    os.system(f"docker run -d --rm -p 8000:8000 -e MODEL_PATH=model_v{version}.pkl $DOCKER_USER/ml-api:v{version}")

def get_next_version():
    latest = get_latest_version()
    return latest + 1

def retrain_model(**kwargs):
    version = get_next_version()
    os.system(f"python train.py v{version} data/iris.csv data/new_data.csv")
    kwargs['ti'].xcom_push(key='version', value=version)

def build_push_deploy_task(**kwargs):
    version = kwargs['ti'].xcom_pull(key='version')
    build_push_deploy(version)

def dag_args():
    return dict(
        owner='airflow',
        start_date=days_ago(1),
        catchup=False
    )

dag = DAG(
    'ml_pipeline_versioned',
    default_args=dag_args(),
    schedule_interval=None,
    description='Versioned ML pipeline with rollback',
)

check_new_data = BashOperator(
    task_id='check_new_data',
    bash_command='test -f data/new_data.csv',
    dag=dag
)


retrain = PythonOperator(
    task_id='retrain_model',
    python_callable=retrain_model,
    dag=dag
)


evaluate = PythonOperator(
    task_id='evaluate_new_model',
    python_callable=evaluate_new_model,
    dag=dag
)


build_push = PythonOperator(
    task_id='build_push_deploy',
    python_callable=build_push_deploy_task,
    dag=dag
)

notify_done = PythonOperator(
    task_id='notify',
    python_callable=notify,
    dag=dag
)

check_new_data >> retrain >> evaluate >> build_push >> notify_done
