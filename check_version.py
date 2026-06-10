from google.cloud import storage
import json
import os
from datetime import datetime

BUCKET_NAME = "bucket_yolo_frelonds"
REMOTE_VERSION_FILE = "latest/version.json"
REMOTE_MODEL_FILE = "latest/yolov8s.hef"

LOCAL_VERSION_FILE = "/home/drone/keys/version.json"
LOCAL_MODEL_FILE = "/home/drone/ros2_ws/src/hailo_ros2/model/model.hef"


def load_local_version():
    if not os.path.exists(LOCAL_VERSION_FILE):
        return None
    with open(LOCAL_VERSION_FILE, "r") as f:
        return json.load(f)["date"]


def download_json(blob_path):
    client = storage.Client()
    bucket = client.bucket(BUCKET_NAME)
    blob = bucket.blob(blob_path)
    data = blob.download_as_text()
    return json.loads(data)


def download_file(blob_path, destination):
    client = storage.Client()
    bucket = client.bucket(BUCKET_NAME)
    blob = bucket.blob(blob_path)
    blob.download_to_filename(destination)
    print(f"Downloaded: {blob_path}")


def is_remote_newer(local_date, remote_date):
    if local_date is None:
        return True

    local_dt = datetime.strptime(local_date, "%Y-%m-%d")
    remote_dt = datetime.strptime(remote_date, "%Y-%m-%d")

    return remote_dt > local_dt


def main():
    print("Checking remote version...")

    remote_version = download_json(REMOTE_VERSION_FILE)["date"]
    local_version = load_local_version()

    print("Local version:", local_version)
    print("Remote version:", remote_version)

    if is_remote_newer(local_version, remote_version):
        print("New model available → downloading...")

        download_file(REMOTE_MODEL_FILE, LOCAL_MODEL_FILE)

        # update local version file
        with open(LOCAL_VERSION_FILE, "w") as f:
            json.dump({"date": remote_version}, f)

        print("Update complete.")
    else:
        print("Model is up to date → skipping download.")


if __name__ == "__main__":
    main()