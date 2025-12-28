import os
import urllib.request

def download_weights():
    """
    Download model weights from cloud storage.
    Replace URLs with your actual Google Drive / Dropbox direct links.
    """
    weights_dir = "task_1_landmark/Model Weights"
    os.makedirs(weights_dir, exist_ok=True)
    
    # Placeholder dictionary: 'filename': 'url'
    weights_urls = {
        # "hypothesis_1_best.pth": "YOUR_DIRECT_DOWNLOAD_LINK_HERE",
        # "hypothesis_2_best.pth": "YOUR_DIRECT_DOWNLOAD_LINK_HERE",
        # "hypothesis_3_best.pth": "YOUR_DIRECT_DOWNLOAD_LINK_HERE",
    }
    
    print(f"Downloading weights to {weights_dir}...")
    
    if not weights_urls:
         print("No URLs configured. Please update 'weights_urls' in download_weights.py with your cloud storage links.")
         return

    for filename, url in weights_urls.items():
        destination = os.path.join(weights_dir, filename)
        if os.path.exists(destination):
            print(f"- {filename} already exists. Skipping.")
            continue
            
        print(f"- Downloading {filename}...")
        try:
            urllib.request.urlretrieve(url, destination)
            print("  Done.")
        except Exception as e:
            print(f"  Failed: {e}")

if __name__ == "__main__":
    download_weights()
