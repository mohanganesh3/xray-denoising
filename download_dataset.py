#!/usr/bin/env python3
"""
Download chest-xray-pneumonia dataset from Kaggle with progress tracking.
Uses kagglehub if available, with fallback to Kaggle API.
"""
import os
import sys

def download_with_kagglehub():
    """Try downloading with kagglehub (shows progress automatically)."""
    try:
        import kagglehub
        print("Using kagglehub to download dataset...")
        path = kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")
        print(f"\nPath to dataset files: {path}")
        return path
    except ImportError:
        print("kagglehub not available, falling back to kaggle API")
        return None
    except Exception as e:
        print(f"kagglehub download failed: {e}")
        return None

def download_with_kaggle_api():
    """Download using Kaggle API with custom progress tracking."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        from tqdm import tqdm
        import zipfile
        
        print("Using Kaggle API to download dataset...")
        api = KaggleApi()
        api.authenticate()
        print("Authenticated successfully")
        
        # Create data directory
        data_dir = "./data"
        os.makedirs(data_dir, exist_ok=True)
        
        # Download the dataset
        dataset_name = "paultimothymooney/chest-xray-pneumonia"
        print(f"Downloading {dataset_name}...")
        
        # Download to zip file first
        zip_path = os.path.join(data_dir, "chest-xray-pneumonia.zip")
        api.dataset_download_files(dataset_name, path=data_dir, unzip=False)
        
        # The API saves it as dataset.zip, rename if needed
        downloaded_zip = os.path.join(data_dir, "chest-xray-pneumonia.zip")
        if not os.path.exists(downloaded_zip):
            # Try common alternative names
            for alt_name in ["chest-xray-pneumonia.zip", "dataset.zip"]:
                alt_path = os.path.join(data_dir, alt_name)
                if os.path.exists(alt_path):
                    downloaded_zip = alt_path
                    break
        
        if os.path.exists(downloaded_zip):
            print(f"\nDownload complete. Extracting...")
            # Extract with progress
            with zipfile.ZipFile(downloaded_zip, 'r') as zip_ref:
                members = zip_ref.namelist()
                for member in tqdm(members, desc="Extracting", unit="file"):
                    zip_ref.extract(member, data_dir)
            
            # Clean up zip file
            os.remove(downloaded_zip)
            print(f"\nExtraction complete!")
            print(f"Path to dataset files: {os.path.abspath(data_dir)}")
            return os.path.abspath(data_dir)
        else:
            print(f"Could not find downloaded zip file")
            return None
            
    except Exception as e:
        print(f"Kaggle API download failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def main():
    # Try kagglehub first (it has built-in progress)
    path = download_with_kagglehub()
    
    # If kagglehub fails, try Kaggle API
    if path is None:
        path = download_with_kaggle_api()
    
    if path:
        print(f"\n✓ Dataset downloaded successfully!")
        print(f"Location: {path}")
        
        # List top-level contents
        if os.path.exists(path):
            print(f"\nContents:")
            for item in os.listdir(path)[:10]:  # Show first 10 items
                item_path = os.path.join(path, item)
                if os.path.isdir(item_path):
                    print(f"  📁 {item}/")
                else:
                    size = os.path.getsize(item_path)
                    print(f"  📄 {item} ({size:,} bytes)")
    else:
        print("\n✗ Download failed. Please try running the command manually:")
        print("  kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p ./data --unzip")
        sys.exit(1)

if __name__ == "__main__":
    main()
