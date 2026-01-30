
from prefect import flow, task
import subprocess

@task
def prepare_data_task():
    # implement your data preparation script path
    subprocess.run(["python", "desktop/ml3/scripts/prepare_data.py"], check=False)

@task
def train_task():
    subprocess.run(["python", "desktop/ml3/scripts/train_pipeline.py"], check=False)

@task
def evaluate_task():
    subprocess.run(["python", "desktop/ml3/scripts/evaluate.py"], check=False)

@flow
def main_flow():
    prepare_data_task()
    train_task()
    evaluate_task()

if __name__ == '__main__':
    main_flow()
