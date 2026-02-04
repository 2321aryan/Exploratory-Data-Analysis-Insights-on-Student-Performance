import requests
import zipfile
import io
import os

def download_data():
    # UCI Machine Learning Repository URL for Student Performance
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student.zip"
    save_dir = "data"
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        
    print(f"Downloading data from {url}...")
    try:
        response = requests.get(url)
        response.raise_for_status()
        
        print("Download complete. Extracting...")
        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
            z.extractall(save_dir)
            print(f"Extracted to {save_dir}/")
            print("Files:", z.namelist())
            
    except Exception as e:
        print(f"Error downloading data: {e}")

if __name__ == "__main__":
    download_data()
